/*
 * The (AA|BC) pass on the GPU (doc/three-centre-aa.md): the same grid and integrand as the host
 * evaluator (three_centre_math.hpp), one triple at a time on its own stream.
 *
 * A chunk is a run of whole radial nodes of one centre. Its candidate points are generated in
 * node order (position, Becke x quadrature weight, screening; a dropped point keeps weight 0),
 * then the cell's points are contracted in one of two ways:
 *
 * - plain: tabulate V_q w for every selected A pair and phi_u phi_v for every B-C orbital pair,
 *   and accumulate result += V prod^T with one DGEMM;
 * - factorized, on a node of the cell's own centre X, where |r - X| is the node's radius r_k:
 *   in A's cell V_q = sum_LM C_q,LM(r_k) Y_LM, in B's (C's) cell phi_u = R_u(r_k) Y_lm(u). A
 *   batched DGEMM over the nodes first sums the angular functions against the other operand,
 *   T_k[LM][uv] = sum_d w Y_LM phi_u phi_v (A) or T_k[q][lm][v] = sum_d w V_q Y_lm phi_v (B),
 *   and a second DGEMM over (node, lm) applies the radial factors. That takes (L+1)^2 angular
 *   rows in place of A's pairs (or B's orbitals): ~2.7x fewer flops on caffeine with a TZP set.
 *
 * A triple whose operand rows leave no room for one node's points (two heavy atoms: thousands of
 * B-C pairs) is evaluated for half of B's orbitals at a time.
 *
 * Chunk sizes depend only on the triple's sizes and a fixed memory budget, so a triple's value
 * does not depend on the device's free memory.
 */

#include "fourier_sto/cuda/three_centre.hpp"

#include "../three_centre_spec.hpp"
#include "cudax/check.cuh"
#include "cudax/device_buf.cuh"
#include "cudax/runtime.hpp"
#include "fourier_sto/cuda/blas.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>

namespace fourier_sto::cuda {
    namespace {

        namespace tc = three_centre;

        constexpr int   kThreads      = 256;
        constexpr usize kMaxChunk     = usize{1} << 20; // candidate points per chunk, at most
        constexpr usize kBudgetBytes  = usize{512} << 20; // per evaluator, fixed: the chunk size must not depend on free memory
        // Tests only: ERI_THREE_CENTRE_BUDGET_MB replaces it, so a small molecule can take the split route.
        usize budget_doubles() {
            const char* mb    = std::getenv("ERI_THREE_CENTRE_BUDGET_MB");
            const long  value = mb == nullptr ? 0 : std::atol(mb);
            return (value > 0 ? static_cast<usize>(value) << 20 : kBudgetBytes) / sizeof(f64);
        }
        constexpr usize kMinNodes     = 16; // a factorized cell needs room for this many nodes' T, else it runs plain
        constexpr int   kYlmA         = tc::kNormRow * tc::kNormRow;
        constexpr int   kYlm          = (tc::kMaxL + 1) * (tc::kMaxL + 1);

        __constant__ f64 c_norm[tc::kNormRow * tc::kNormRow];

        unsigned blocks(usize n) { return static_cast<unsigned>((n + kThreads - 1) / kThreads); }

        /**
         * Slot i of the chunk's nodes k0 .. k0 + nk - 1 (slot_first: their first slots, from the
         * chunk's 0): its point and weight, 0 when dropped or for a padding slot past the node's
         * directions (placed on its first direction). Counts the kept points.
         */
        __global__ void generate(tc::GridView g, const u64* slot_first, int k0, int nk, u32 n, f64* x, f64* y, f64* z, f64* w,
                                 unsigned long long* kept) {
            const u32 i    = blockIdx.x * blockDim.x + threadIdx.x;
            bool      keep = false;
            if (i < n) {
                int lo = 0, hi = nk - 1; // the last node whose first slot is <= i
                while (lo < hi) {
                    const int mid = (lo + hi + 1) / 2;
                    if (slot_first[mid] - slot_first[0] <= i) {
                        lo = mid;
                    } else {
                        hi = mid - 1;
                    }
                }
                const tc::Node& nd  = g.nodes[k0 + lo];
                const u64       dir = i - (slot_first[lo] - slot_first[0]);
                f64             p[3];
                f64             wt  = 0.0;
                if (dir < nd.n_dirs) {
                    wt = tc::grid_point(g, k0 + lo, nd.first + dir, p);
                } else {
                    const tc::Direction& d = g.dirs[nd.dirs_first];
                    const f64*           X = g.xyz[nd.centre];
                    p[0]                   = X[0] + nd.r * d.x;
                    p[1]                   = X[1] + nd.r * d.y;
                    p[2]                   = X[2] + nd.r * d.z;
                }
                x[i]         = p[0];
                y[i]         = p[1];
                z[i]         = p[2];
                w[i]         = wt;
                keep         = wt != 0.0;
            }
            const unsigned ballot = __ballot_sync(0xffffffffU, keep);
            if ((threadIdx.x & 31U) == 0 && ballot != 0U) {
                atomicAdd(kept, static_cast<unsigned long long>(__popc(ballot)));
            }
        }

        /** One orbital of an atom at distance (dx, dy, dz): its shell's radial times Y. */
        __device__ inline f64 radial_part(const tc::Shell& sh, f64 r) { return sh.norm * tc::ipow(r, sh.n - 1) * exp(-sh.zeta * r); }

        constexpr int kMaxFusedOrbitals = 96; // orbitals of one atom a thread keeps
        struct Point3 {
            f64 x, y, z;
        };
        struct AtomView {
            Point3             xyz;
            int                lmax, n_orbitals;
            const tc::Orbital* orbitals;
            const tc::Shell*   shells;
        };

        /** phi[o] for every orbital of `atom` at point (x, y, z). */
        __device__ inline void atom_orbitals(const AtomView& atom, f64 x, f64 y, f64 z, f64* phi) {
            const f64 dx = x - atom.xyz.x, dy = y - atom.xyz.y, dz = z - atom.xyz.z;
            const f64 r  = fmax(sqrt(dx * dx + dy * dy + dz * dz), 1e-300);
            f64       ylm[(tc::kMaxL + 1) * (tc::kMaxL + 1)];
            tc::real_harmonics(atom.lmax, dx, dy, dz, r, c_norm, ylm);
            int last = -1;
            f64 rad  = 0.0;
            for (int o = 0; o < atom.n_orbitals; ++o) {
                if (atom.orbitals[o].shell != last) {
                    last = atom.orbitals[o].shell;
                    rad  = radial_part(atom.shells[last], r);
                }
                phi[o] = rad * ylm[atom.orbitals[o].lm];
            }
        }

        struct PotentialView {
            Point3            xyz;
            int               big_lmax, n_pairs;
            const int*        term_first;
            const tc::Term*   terms;
            const int*        radial_first;
            const int*        radial_count;
            const tc::Radial* radials;
        };

        /**
         * w_p V_q(r_p) for every selected A pair q (the A harmonics and each shell pair's radials
         * stay in the thread): written as v[q ld + p], or, TimesB, as v[(q nb + u) ld + p] times
         * B's orbital u (nb <= kMaxFusedOrbitals), for the GEMM against C's orbitals.
         */
        template <bool TimesB>
        __global__ void potentials(u32 m, usize ld, PotentialView a, AtomView b, const f64* X, const f64* Y, const f64* Z,
                                   const f64* W, f64* v) {
            const u32 p = blockIdx.x * blockDim.x + threadIdx.x;
            if (p >= m) {
                return;
            }
            f64 phi_b[TimesB ? kMaxFusedOrbitals : 1];
            if constexpr (TimesB) {
                atom_orbitals(b, X[p], Y[p], Z[p], phi_b);
            }
            const f64 dx = X[p] - a.xyz.x, dy = Y[p] - a.xyz.y, dz = Z[p] - a.xyz.z;
            const f64 r  = fmax(sqrt(dx * dx + dy * dy + dz * dz), 1e-300);
            f64       ylm[kYlmA];
            tc::real_harmonics(a.big_lmax, dx, dy, dz, r, c_norm, ylm);
            f64       rad[tc::kMaxBigL + 1];
            int       cached = -1;
            const f64 w      = W[p];
            for (int q = 0; q < a.n_pairs; ++q) {
                const int first = a.radial_first[q];
                if (first != cached) {
                    tc::shell_pair_radials(a.radials + first, a.radial_count[q], r, rad);
                    cached = first;
                }
                f64 sum = 0.0;
                for (int t = a.term_first[q]; t < a.term_first[q + 1]; ++t) {
                    const tc::Term term = a.terms[t];
                    sum += term.gaunt * rad[term.radial - first] * ylm[term.lm];
                }
                if constexpr (TimesB) {
                    for (int u = 0; u < b.n_orbitals; ++u) {
                        v[(static_cast<usize>(q) * b.n_orbitals + u) * ld + p] = sum * w * phi_b[u];
                    }
                } else {
                    v[q * ld + p] = sum * w;
                }
            }
        }

        /** prod[(u nc + v) ld + p] = phi_u(r_p) phi_v(r_p), u on B, v on C (nc <= kMaxFusedOrbitals). */
        __global__ void bc_products(u32 m, usize ld, Point3 b, Point3 c, int lmax_b, int lmax_c, int nb, int nc,
                                    const tc::Orbital* ob, const tc::Shell* sb, const tc::Orbital* oc, const tc::Shell* sc,
                                    const f64* X, const f64* Y, const f64* Z, f64* prod) {
            const u32 p = blockIdx.x * blockDim.x + threadIdx.x;
            if (p >= m) {
                return;
            }
            f64 ylm[(tc::kMaxL + 1) * (tc::kMaxL + 1)];
            f64 phi_c[kMaxFusedOrbitals];
            {
                const f64 dx = X[p] - c.x, dy = Y[p] - c.y, dz = Z[p] - c.z;
                const f64 r  = fmax(sqrt(dx * dx + dy * dy + dz * dz), 1e-300);
                tc::real_harmonics(lmax_c, dx, dy, dz, r, c_norm, ylm);
                int last = -1;
                f64 rad  = 0.0;
                for (int o = 0; o < nc; ++o) {
                    if (oc[o].shell != last) {
                        last = oc[o].shell;
                        rad  = radial_part(sc[last], r);
                    }
                    phi_c[o] = rad * ylm[oc[o].lm];
                }
            }
            const f64 dx = X[p] - b.x, dy = Y[p] - b.y, dz = Z[p] - b.z;
            const f64 r  = fmax(sqrt(dx * dx + dy * dy + dz * dz), 1e-300);
            tc::real_harmonics(lmax_b, dx, dy, dz, r, c_norm, ylm);
            int last = -1;
            f64 rad  = 0.0;
            for (int u = 0; u < nb; ++u) {
                if (ob[u].shell != last) {
                    last = ob[u].shell;
                    rad  = radial_part(sb[last], r);
                }
                const f64 phi_u = rad * ylm[ob[u].lm];
                for (int o = 0; o < nc; ++o) {
                    prod[(u * nc + o) * ld + p] = phi_u * phi_c[o];
                }
            }
        }

        /** f[o * ld + p] = phi_o(r_p) for the orbitals of one atom at (cx, cy, cz). */
        __global__ void orbitals(u32 m, usize ld, f64 cx, f64 cy, f64 cz, int lmax, int n_orbitals, const tc::Orbital* orb,
                                 const tc::Shell* shells, const f64* X, const f64* Y, const f64* Z, f64* f) {
            const u32 p = blockIdx.x * blockDim.x + threadIdx.x;
            if (p >= m) {
                return;
            }
            const f64 dx = X[p] - cx, dy = Y[p] - cy, dz = Z[p] - cz;
            const f64 r  = fmax(sqrt(dx * dx + dy * dy + dz * dz), 1e-300);
            f64       ylm[(tc::kMaxL + 1) * (tc::kMaxL + 1)];
            tc::real_harmonics(lmax, dx, dy, dz, r, c_norm, ylm);
            int last = -1;
            f64 rad  = 0.0;
            for (int o = 0; o < n_orbitals; ++o) {
                const tc::Orbital ob = orb[o];
                if (ob.shell != last) {
                    const tc::Shell sh = shells[ob.shell];
                    rad                = sh.norm * tc::ipow(r, sh.n - 1) * exp(-sh.zeta * r);
                    last               = ob.shell;
                }
                f[o * ld + p] = rad * ylm[ob.lm];
            }
        }

        __global__ void products(u32 m, usize ld, int nb, int nc, const f64* fb, const f64* fc, f64* prod) {
            const u32 p  = blockIdx.x * blockDim.x + threadIdx.x;
            const int uv = static_cast<int>(blockIdx.y);
            if (p >= m || uv >= nb * nc) {
                return;
            }
            prod[uv * ld + p] = fb[(uv / nc) * ld + p] * fc[(uv % nc) * ld + p];
        }

        // ---------------------------------------------------------------- factorized cells

        /** out[LM ld + p] = w_p Y_LM(r_p - A), LM < (big_lmax + 1)^2: A's angular operand in its own cell. */
        __global__ void a_harmonics(u32 m, usize ld, Point3 a, int big_lmax, const f64* X, const f64* Y, const f64* Z,
                                    const f64* W, f64* out) {
            const u32 p = blockIdx.x * blockDim.x + threadIdx.x;
            if (p >= m) {
                return;
            }
            const f64 dx = X[p] - a.x, dy = Y[p] - a.y, dz = Z[p] - a.z;
            const f64 r  = fmax(sqrt(dx * dx + dy * dy + dz * dz), 1e-300);
            f64       ylm[kYlmA];
            tc::real_harmonics(big_lmax, dx, dy, dz, r, c_norm, ylm);
            const f64 w = W[p];
            for (int lm = 0; lm < (big_lmax + 1) * (big_lmax + 1); ++lm) {
                out[lm * ld + p] = w * ylm[lm];
            }
        }

        /**
         * out[(lm n + o) ld + p] = Y_lm(r_p - X) phi_o(r_p), lm < (lmax_x + 1)^2, o over the n
         * orbitals of `other`: the operand of B's (C's) own cell, X = B (C) and other = C (B).
         */
        __global__ void side_harmonics(u32 m, usize ld, Point3 x, int lmax_x, AtomView other, const f64* X, const f64* Y,
                                       const f64* Z, f64* out) {
            const u32 p = blockIdx.x * blockDim.x + threadIdx.x;
            if (p >= m) {
                return;
            }
            f64 ylm_x[kYlm], ylm_o[kYlm];
            {
                const f64 dx = X[p] - x.x, dy = Y[p] - x.y, dz = Z[p] - x.z;
                tc::real_harmonics(lmax_x, dx, dy, dz, fmax(sqrt(dx * dx + dy * dy + dz * dz), 1e-300), c_norm, ylm_x);
            }
            const f64 dx = X[p] - other.xyz.x, dy = Y[p] - other.xyz.y, dz = Z[p] - other.xyz.z;
            const f64 r  = fmax(sqrt(dx * dx + dy * dy + dz * dz), 1e-300);
            tc::real_harmonics(other.lmax, dx, dy, dz, r, c_norm, ylm_o);
            const int nlm  = (lmax_x + 1) * (lmax_x + 1);
            const int n    = other.n_orbitals;
            int       last = -1;
            f64       rad  = 0.0;
            for (int o = 0; o < n; ++o) {
                if (other.orbitals[o].shell != last) {
                    last = other.orbitals[o].shell;
                    rad  = radial_part(other.shells[last], r);
                }
                const f64 phi = rad * ylm_o[other.orbitals[o].lm];
                for (int lm = 0; lm < nlm; ++lm) {
                    out[(static_cast<usize>(lm) * n + o) * ld + p] = ylm_x[lm] * phi;
                }
            }
        }

        /**
         * A's radial coefficients on the chunk's nk nodes: cm[q kk + k nlm + LM] = gaunt R_L(r_k) for
         * each term of pair q (kk = nk nlm; cm zeroed first), so that V_q = sum_LM cm Y_LM there.
         */
        __global__ void a_coefficients(int nk, const tc::Node* nodes, int nlm, PotentialView a, f64* cm) {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= nk * a.n_pairs) {
                return;
            }
            const int k = i % nk, q = i / nk;
            f64       rad[tc::kMaxBigL + 1];
            const int first = a.radial_first[q];
            tc::shell_pair_radials(a.radials + first, a.radial_count[q], nodes[k].r, rad);
            f64* out = cm + static_cast<usize>(q) * nk * nlm + static_cast<usize>(k) * nlm;
            for (int t = a.term_first[q]; t < a.term_first[q + 1]; ++t) {
                const tc::Term term = a.terms[t];
                out[term.lm] += term.gaunt * rad[term.radial - first];
            }
        }

        /** The cell owner's radials on the chunk's nk nodes: rr[o jj + k nlm + lm_o] = R_o(r_k) (jj = nk nlm; rr zeroed first). */
        __global__ void side_radials(int nk, const tc::Node* nodes, int nlm, AtomView x, f64* rr) {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= nk * x.n_orbitals) {
                return;
            }
            const int         k = i % nk, o = i / nk;
            const tc::Orbital ob = x.orbitals[o];
            rr[static_cast<usize>(o) * nk * nlm + static_cast<usize>(k) * nlm + ob.lm] = radial_part(x.shells[ob.shell], nodes[k].r);
        }

        /** res[q nbc + u nc + v] += the B cell's sum at q + na (v + nc u) and the C cell's at q + na (u + nb v). */
        __global__ void add_cells(usize na, int nb, int nc, const f64* out_b, const f64* out_c, f64* res) {
            const usize i = static_cast<usize>(blockIdx.x) * blockDim.x + threadIdx.x;
            const usize nbc = static_cast<usize>(nb) * nc;
            if (i >= na * nbc) {
                return;
            }
            const usize q = i / nbc, u = (i % nbc) / nc, v = i % nc;
            f64         sum = res[i];
            if (out_b != nullptr) {
                sum += out_b[q + na * (v + nc * u)];
            }
            if (out_c != nullptr) {
                sum += out_c[q + na * (u + nb * v)];
            }
            res[i] = sum;
        }

        /** A factorized node's slots: its directions padded to n_theta a multiple of 4 (at most cap), so nodes batch together. */
        u32 padded_slots(u32 n_dirs, u32 cap) {
            const auto nt  = static_cast<u32>(std::lround(std::sqrt(n_dirs / 2.0)));
            const u32  nt4 = (nt + 3) / 4 * 4;
            return std::max(n_dirs, std::min(2 * nt4 * nt4, cap));
        }

        template <class T> void upload(cudax::DeviceBuf<T>& buf, const vec<T>& host, cudaStream_t stream) {
            if (buf.size() < host.size()) {
                buf = cudax::DeviceBuf<T>(std::max<usize>(host.size(), 2 * buf.size()));
            }
            if (!host.empty()) {
                CUDAX_CHECK(cudaMemcpyAsync(buf.data(), host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
            }
        }

        /** How one centre's cell is contracted: factorized (angular rows nlm) or plain. */
        struct CellPlan {
            bool  factor = false;
            usize nlm    = 0;
            usize rows   = 0; // operand rows per point
            usize t_size = 0; // per node: T plus the radial coefficients
        };

        class CudaThreeCentre final : public ThreeCentreDevice {
          public:
            CudaThreeCentre() : budget_(budget_doubles()), arena_(budget_), kept_count_(1) {
                const char* profile = std::getenv("ERI_THREE_CENTRE_PROFILE");
                profile_            = profile != nullptr && *profile != '\0' && std::string{profile} != "0";
                // Tuning only: the cells (a, b, c) that may run factorized, default all; "off" = none.
                const char* factor = std::getenv("ERI_THREE_CENTRE_FACTORIZE");
                const std::string cells = factor == nullptr ? "abc" : factor;
                for (int c = 0; c < 3; ++c) {
                    factorize_[c] = cells.find(static_cast<char>('a' + c)) != std::string::npos;
                }
                if (profile_) {
                    for (auto& e : events_) {
                        CUDAX_CHECK(cudaEventCreate(&e));
                    }
                }
                CUDAX_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
                ERI_CUBLAS_CHECK(cublasCreate(&blas_));
                ERI_CUBLAS_CHECK(cublasSetStream(blas_, stream_));
            }

            ~CudaThreeCentre() override {
                if (profile_) {
                    static const char* names[kPhases] = {"generate", "potentials", "orbitals", "node-dgemm", "dgemm"};
                    std::fprintf(stderr, "three-centre cuda profile (ms):");
                    for (int k = 0; k < kPhases; ++k) {
                        std::fprintf(stderr, " %s %.1f", names[k], phase_ms_[0][k] + phase_ms_[1][k] + phase_ms_[2][k]);
                    }
                    std::fprintf(stderr, "; %llu candidate points, %llu slots, %llu kept\n", static_cast<unsigned long long>(candidates_),
                                 static_cast<unsigned long long>(slots_total_), static_cast<unsigned long long>(kept_));
                    for (int c = 0; c < 3; ++c) {
                        std::fprintf(stderr, "  cell %c:", "ABC"[c]);
                        for (int k = 0; k < kPhases; ++k) {
                            std::fprintf(stderr, " %s %.1f", names[k], phase_ms_[c][k]);
                        }
                        std::fprintf(stderr, "\n");
                    }
                    for (auto& e : events_) {
                        (void)cudaEventDestroy(e);
                    }
                }
                if (blas_ != nullptr) {
                    (void)cublasDestroy(blas_);
                }
                if (stream_ != nullptr) {
                    (void)cudaStreamDestroy(stream_);
                }
            }

            usize evaluate(const tc::TripleSpec& s, f64* result) override {
                if (!plan(s)) {
                    return evaluate_split(s, result);
                }
                const usize na = s.n_a(), nb = s.orbitals_b.size(), nc = s.orbitals_c.size(), nbc = nb * nc;
                if (s.directions.get() != directions_) {
                    upload(dirs_, s.directions->dirs, stream_);
                    CUDAX_CHECK(cudaMemcpyToSymbolAsync(c_norm, s.norm.data(), sizeof(f64) * s.norm.size(), 0,
                                                        cudaMemcpyHostToDevice, stream_));
                    directions_ = s.directions.get();
                }
                upload(nodes_, s.nodes, stream_);
                upload(radials_, s.radials, stream_);
                upload(terms_, s.terms, stream_);
                upload(term_first_, s.term_first, stream_);
                upload(radial_first_, s.pair_radial_first, stream_);
                upload(radial_count_, s.pair_radial_count, stream_);
                upload(shells_b_, s.shells_b, stream_);
                upload(shells_c_, s.shells_c, stream_);
                upload(orbitals_b_, s.orbitals_b, stream_);
                upload(orbitals_c_, s.orbitals_c, stream_);

                // Slots: a factorized cell's nodes are padded (weight 0) to a few sizes, one batched GEMM per size.
                slots_.resize(s.nodes.size());
                slot_first_.resize(s.nodes.size() + 1);
                slot_first_[0] = 0;
                for (usize k = 0; k < s.nodes.size(); ++k) {
                    const tc::Node& nd = s.nodes[k];
                    slots_[k]          = plan_[nd.centre].factor ? padded_slots(nd.n_dirs, max_dirs_) : nd.n_dirs;
                    slot_first_[k + 1] = slot_first_[k] + slots_[k];
                }
                upload(slot_first_dev_, slot_first_, stream_);
                f64* const base = arena_.data();
                X_              = base;
                Y_              = X_ + chunk_;
                Z_              = Y_ + chunk_;
                W_              = Z_ + chunk_;
                rows_           = W_ + chunk_; // operand rows, laid out per cell
                t_              = base + point_budget_;
                a_view_ = PotentialView{Point3{s.xyz[0][0], s.xyz[0][1], s.xyz[0][2]}, s.big_lmax, static_cast<int>(na),
                                        term_first_.data(), terms_.data(), radial_first_.data(), radial_count_.data(), radials_.data()};
                b_view_ = AtomView{Point3{s.xyz[1][0], s.xyz[1][1], s.xyz[1][2]}, s.lmax_b, static_cast<int>(nb), orbitals_b_.data(),
                                   shells_b_.data()};
                c_view_ = AtomView{Point3{s.xyz[2][0], s.xyz[2][1], s.xyz[2][2]}, s.lmax_c, static_cast<int>(nc), orbitals_c_.data(),
                                   shells_c_.data()};

                for (auto* buf : {&res_, &out_b_, &out_c_}) {
                    if (buf->size() < na * nbc) {
                        *buf = cudax::DeviceBuf<f64>(na * nbc);
                    }
                    CUDAX_CHECK(cudaMemsetAsync(buf->data(), 0, na * nbc * sizeof(f64), stream_));
                }
                CUDAX_CHECK(cudaMemsetAsync(kept_count_.data(), 0, sizeof(unsigned long long), stream_));
                const tc::GridView g = s.view(dirs_.data(), nodes_.data(), shells_b_.data(), shells_c_.data());
                // Chunks: runs of whole nodes of one centre, within the point (and, factorized, node) capacity.
                for (usize k0 = 0; k0 < s.nodes.size();) {
                    const int   ci    = s.nodes[k0].centre;
                    const usize limit = plan_[ci].factor ? max_nodes_ : s.nodes.size();
                    usize       k1 = k0, n = 0;
                    while (k1 < s.nodes.size() && s.nodes[k1].centre == ci && n + slots_[k1] <= chunk_ && k1 - k0 < limit) {
                        n += slots_[k1++];
                    }
                    process(s, g, k0, k1, n);
                    k0 = k1;
                }
                if (plan_[1].factor || plan_[2].factor) {
                    add_cells<<<blocks(na * nbc), kThreads, 0, stream_>>>(na, static_cast<int>(nb), static_cast<int>(nc),
                                                                         plan_[1].factor ? out_b_.data() : nullptr,
                                                                         plan_[2].factor ? out_c_.data() : nullptr, res_.data());
                    CUDAX_CHECK(cudaGetLastError());
                }
                unsigned long long kept = 0;
                CUDAX_CHECK(cudaMemcpyAsync(&kept, kept_count_.data(), sizeof kept, cudaMemcpyDeviceToHost, stream_));
                CUDAX_CHECK(cudaMemcpyAsync(result, res_.data(), na * nbc * sizeof(f64), cudaMemcpyDeviceToHost, stream_));
                CUDAX_CHECK(cudaStreamSynchronize(stream_));
                candidates_ += s.n_candidates;
                slots_total_ += slot_first_.back();
                kept_ += kept;
                return static_cast<usize>(kept);
            }

          private:
            static constexpr int kPhases = 5;
            bool                 profile_ = false, factorize_[3] = {true, true, true};
            cudaEvent_t          events_[kPhases + 1]{};
            f64                  phase_ms_[3][kPhases]{}; // per cell
            int                  cell_ = 0;
            bool                 marked_[kPhases + 1]{};
            u64                  candidates_ = 0, slots_total_ = 0, kept_ = 0;

            // The current triple's layout (evaluate sets it, process uses it).
            CellPlan      plan_[3];
            bool          times_b_ = false, fused_ = true;
            usize         chunk_ = 0, max_nodes_ = 0, point_budget_ = 0;
            u32           max_dirs_ = 0;
            vec<u32>      slots_;      // per node: its directions, padded in factorized cells
            vec<u64>      slot_first_; // prefix sums of slots_
            f64 *         X_ = nullptr, *Y_ = nullptr, *Z_ = nullptr, *W_ = nullptr, *rows_ = nullptr, *t_ = nullptr;
            PotentialView a_view_{};
            AtomView      b_view_{}, c_view_{};

            /** Lay the triple out within the memory budget (the members process uses); false when one node's points do not fit. */
            bool plan(const tc::TripleSpec& s) {
                const usize na = s.n_a(), nb = s.orbitals_b.size(), nc = s.orbitals_c.size(), nbc = nb * nc;
                const usize kMax = static_cast<usize>(kMaxFusedOrbitals);
                // Plain cells: GEMM (V_q w) against (phi_u phi_v), or (V_q w phi_u) against phi_v,
                // whichever writes fewer operand rows per point.
                const usize rows_products = na + nbc + (nc <= kMax ? 0 : nb + nc);
                const usize rows_times_b  = na * nb + nc;
                times_b_                  = nb <= kMax && rows_times_b < rows_products;
                fused_                    = nc <= kMax;
                const usize rows_plain    = times_b_ ? rows_times_b : rows_products;
                // Factorized cells, where the angular rows are fewer than what they replace.
                const auto sq    = [](int l) { return static_cast<usize>((l + 1) * (l + 1)); };
                CellPlan&  pa    = plan_[0];
                CellPlan&  pb    = plan_[1];
                CellPlan&  pc    = plan_[2];
                pa               = CellPlan{factorize_[0] && sq(s.big_lmax) < na, sq(s.big_lmax), 0, 0};
                pa.rows          = pa.nlm + nbc + (fused_ ? 0 : nb + nc);
                pa.t_size        = pa.nlm * (nbc + na);
                pb               = CellPlan{factorize_[1] && sq(s.lmax_b) < nb, sq(s.lmax_b), 0, 0};
                pb.rows          = na + pb.nlm * nc;
                pb.t_size        = pb.nlm * (na * nc + nb);
                pc               = CellPlan{factorize_[2] && sq(s.lmax_c) < nc, sq(s.lmax_c), 0, 0};
                pc.rows          = na + pc.nlm * nb;
                pc.t_size        = pc.nlm * (na * nb + nc);
                // A quarter of the budget holds the factorized cells' per-node T (at least kMinNodes nodes).
                const usize t_budget = budget_ / 4;
                usize       per_point = 0, per_node = 0;
                for (CellPlan& p : plan_) {
                    p.factor = p.factor && p.t_size * kMinNodes <= t_budget;
                    per_point = std::max(per_point, 4 + (p.factor ? p.rows : rows_plain));
                    per_node  = std::max(per_node, p.factor ? p.t_size : 0);
                }
                point_budget_ = budget_ - (per_node > 0 ? t_budget : 0);
                max_dirs_     = 0;
                for (const tc::Node& nd : s.nodes) {
                    max_dirs_ = std::max(max_dirs_, nd.n_dirs);
                }
                chunk_     = std::min<usize>(point_budget_ / per_point / 256 * 256, kMaxChunk);
                max_nodes_ = per_node > 0 ? t_budget / per_node : s.nodes.size() + 1;
                return chunk_ >= max_dirs_;
            }

            /**
             * A triple with too many B-C pairs for the budget (two heavy atoms): the same grid with
             * each half of B's orbitals in turn. The split depends on the triple's sizes only.
             */
            usize evaluate_split(const tc::TripleSpec& s, f64* result) {
                const usize na = s.n_a(), nb = s.orbitals_b.size(), nc = s.orbitals_c.size();
                if (nb < 2) {
                    throw std::runtime_error("three-centre CUDA evaluator: a triple too large for its memory budget");
                }
                usize       kept = 0;
                vec<f64>    part;
                const usize half = nb / 2;
                for (const auto& [first, last] : {std::pair<usize, usize>{0, half}, std::pair<usize, usize>{half, nb}}) {
                    tc::TripleSpec sub = s;
                    sub.orbitals_b.assign(s.orbitals_b.begin() + static_cast<std::ptrdiff_t>(first),
                                          s.orbitals_b.begin() + static_cast<std::ptrdiff_t>(last));
                    const usize row = (last - first) * nc;
                    part.resize(na * row);
                    kept = evaluate(sub, part.data()); // the points kept depend on the grid and the shells only
                    for (usize q = 0; q < na; ++q) {
                        std::copy_n(part.data() + q * row, row, result + (q * nb + first) * nc);
                    }
                }
                return kept;
            }

            /** Nodes [k0, k1) of one centre, n candidate points: generate, tabulate, accumulate into res_. */
            void process(const tc::TripleSpec& s, const tc::GridView& g, usize k0, usize k1, usize n) {
                const usize na = s.n_a(), nb = s.orbitals_b.size(), nc = s.orbitals_c.size(), nbc = nb * nc;
                const usize ld = chunk_;
                const int   ci = s.nodes[k0].centre;
                const u32   m  = static_cast<u32>(n);
                cell_          = ci;
                const int   nk = static_cast<int>(k1 - k0);
                mark(0);
                generate<<<blocks(n), kThreads, 0, stream_>>>(g, slot_first_dev_.data() + k0, static_cast<int>(k0), nk, m, X_, Y_, Z_, W_,
                                                              kept_count_.data());
                CUDAX_CHECK(cudaGetLastError());
                mark(1);
                const f64       one  = 1.0;
                const CellPlan& plan = plan_[ci];
                if (!plan.factor) {
                    f64* v = rows_;
                    if (times_b_) {
                        f64* fc = v + na * nb * ld;
                        potentials<true><<<blocks(n), kThreads, 0, stream_>>>(m, ld, a_view_, b_view_, X_, Y_, Z_, W_, v);
                        mark(2);
                        orbital_table(m, c_view_, fc);
                        mark(3);
                        mark(4);
                        // result (row-major na x nb x nc) as column-major nc x (na nb)
                        ERI_CUBLAS_CHECK(cublasDgemm(blas_, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(nc), static_cast<int>(na * nb),
                                                     static_cast<int>(m), &one, fc, static_cast<int>(ld), v, static_cast<int>(ld), &one,
                                                     res_.data(), static_cast<int>(nc)));
                    } else {
                        f64* prod = v + na * ld;
                        potentials<false><<<blocks(n), kThreads, 0, stream_>>>(m, ld, a_view_, b_view_, X_, Y_, Z_, W_, v);
                        mark(2);
                        pair_products(m, prod, prod + nbc * ld);
                        mark(3);
                        mark(4);
                        // result as column-major nbc x na
                        ERI_CUBLAS_CHECK(cublasDgemm(blas_, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(nbc), static_cast<int>(na),
                                                     static_cast<int>(m), &one, prod, static_cast<int>(ld), v, static_cast<int>(ld), &one,
                                                     res_.data(), static_cast<int>(nbc)));
                    }
                    CUDAX_CHECK(cudaGetLastError());
                    mark(5);
                    collect();
                    return;
                }
                const usize nlm = plan.nlm;
                const usize kk  = nlm * static_cast<usize>(nk); // (node, lm) rows of the second GEMM
                if (ci == 0) {
                    // T_k = prod_k^T (wY)_k: column-major nbc x (nlm nk); then res += T cm.
                    f64* wy   = rows_;
                    f64* prod = wy + nlm * ld;
                    f64* t    = t_;
                    f64* cm   = t + nbc * kk;
                    a_harmonics<<<blocks(n), kThreads, 0, stream_>>>(m, ld, a_view_.xyz, s.big_lmax, X_, Y_, Z_, W_, wy);
                    mark(2);
                    pair_products(m, prod, prod + nbc * ld);
                    CUDAX_CHECK(cudaMemsetAsync(cm, 0, kk * na * sizeof(f64), stream_));
                    a_coefficients<<<blocks(static_cast<usize>(nk) * na), kThreads, 0, stream_>>>(nk, nodes_.data() + k0,
                                                                                                    static_cast<int>(nlm), a_view_, cm);
                    CUDAX_CHECK(cudaGetLastError());
                    mark(3);
                    node_gemms(k0, k1, nbc, nlm, prod, wy, t, nbc, nbc * nlm);
                    mark(4);
                    ERI_CUBLAS_CHECK(cublasDgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(nbc), static_cast<int>(na),
                                                 static_cast<int>(kk), &one, t, static_cast<int>(nbc), cm, static_cast<int>(kk), &one,
                                                 res_.data(), static_cast<int>(nbc)));
                } else {
                    // B's cell (C's mirrors it): T_k = V_k^T side_k, sum_d w V_q Y_lm phi_v at
                    // q + na (v + nc (lm + nlm k)); then out_b[(q, v)][u] += sum_(k, lm) T rr, rr = R_u(r_k).
                    const bool      on_b  = ci == 1;
                    const AtomView& own   = on_b ? b_view_ : c_view_;
                    const AtomView& other = on_b ? c_view_ : b_view_;
                    const usize     n_own = on_b ? nb : nc, n_other = on_b ? nc : nb;
                    f64*            v     = rows_;
                    f64*            side  = v + na * ld;
                    f64*            t     = t_;
                    f64*            rr    = t + na * n_other * kk;
                    potentials<false><<<blocks(n), kThreads, 0, stream_>>>(m, ld, a_view_, b_view_, X_, Y_, Z_, W_, v);
                    mark(2);
                    side_harmonics<<<blocks(n), kThreads, 0, stream_>>>(m, ld, own.xyz, own.lmax, other, X_, Y_, Z_, side);
                    CUDAX_CHECK(cudaMemsetAsync(rr, 0, kk * n_own * sizeof(f64), stream_));
                    side_radials<<<blocks(static_cast<usize>(nk) * n_own), kThreads, 0, stream_>>>(nk, nodes_.data() + k0,
                                                                                                     static_cast<int>(nlm), own, rr);
                    CUDAX_CHECK(cudaGetLastError());
                    mark(3);
                    node_gemms(k0, k1, na, nlm * n_other, v, side, t, na, na * nlm * n_other);
                    mark(4);
                    ERI_CUBLAS_CHECK(cublasDgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(na * n_other), static_cast<int>(n_own),
                                                 static_cast<int>(kk), &one, t, static_cast<int>(na * n_other), rr, static_cast<int>(kk), &one,
                                                 (on_b ? out_b_ : out_c_).data(), static_cast<int>(na * n_other)));
                }
                mark(5);
                collect();
            }

            /**
             * Per node k of [k0, k1): T_k = left_k^T right_k over its slots (left: rows_l operand
             * rows, right: cols), into t + (k - k0) t_stride with leading dimension ldt. Nodes with
             * equal slot counts are consecutive: one strided batch per run.
             */
            void node_gemms(usize k0, usize k1, usize rows_l, usize cols, const f64* left, const f64* right, f64* t, usize ldt,
                            usize t_stride) {
                const f64 one = 1.0, zero = 0.0;
                const int ld  = static_cast<int>(chunk_);
                for (usize r0 = k0; r0 < k1;) {
                    const u32 nd = slots_[r0];
                    usize     r1 = r0;
                    while (r1 < k1 && slots_[r1] == nd) {
                        ++r1;
                    }
                    const usize p0 = slot_first_[r0] - slot_first_[k0];
                    ERI_CUBLAS_CHECK(cublasDgemmStridedBatched(blas_, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(rows_l), static_cast<int>(cols),
                                                               static_cast<int>(nd), &one, left + p0, ld, static_cast<long long>(nd), right + p0,
                                                               ld, static_cast<long long>(nd), &zero, t + (r0 - k0) * t_stride,
                                                               static_cast<int>(ldt), static_cast<long long>(t_stride), static_cast<int>(r1 - r0)));
                    r0 = r1;
                }
            }

            /** f[o ld + p] = phi_o at the chunk's points, for one atom's orbitals. */
            void orbital_table(u32 m, const AtomView& atom, f64* f) {
                orbitals<<<blocks(m), kThreads, 0, stream_>>>(m, chunk_, atom.xyz.x, atom.xyz.y, atom.xyz.z, atom.lmax, atom.n_orbitals,
                                                              atom.orbitals, atom.shells, X_, Y_, Z_, f);
                CUDAX_CHECK(cudaGetLastError());
            }

            /** prod[(u nc + v) ld + p] = phi_u phi_v (scratch: nb + nc rows, used when nc is too large to fuse). */
            void pair_products(u32 m, f64* prod, f64* scratch) {
                const int nb = b_view_.n_orbitals, nc = c_view_.n_orbitals;
                if (fused_) {
                    bc_products<<<blocks(m), kThreads, 0, stream_>>>(m, chunk_, b_view_.xyz, c_view_.xyz, b_view_.lmax, c_view_.lmax, nb, nc,
                                                                     b_view_.orbitals, b_view_.shells, c_view_.orbitals, c_view_.shells,
                                                                     X_, Y_, Z_, prod);
                } else {
                    f64* fb = scratch;
                    f64* fc = scratch + static_cast<usize>(nb) * chunk_;
                    orbital_table(m, b_view_, fb);
                    orbital_table(m, c_view_, fc);
                    products<<<dim3(blocks(m), static_cast<unsigned>(nb * nc)), kThreads, 0, stream_>>>(m, chunk_, nb, nc, fb, fc, prod);
                }
                CUDAX_CHECK(cudaGetLastError());
            }

            void mark(int k) {
                if (profile_) {
                    CUDAX_CHECK(cudaEventRecord(events_[k], stream_));
                    marked_[k] = true;
                }
            }
            /** Add the phases recorded in one chunk. */
            void collect() {
                if (!profile_) {
                    return;
                }
                CUDAX_CHECK(cudaEventSynchronize(events_[kPhases]));
                for (int k = 0; k < kPhases; ++k) {
                    if (marked_[k] && marked_[k + 1]) {
                        float ms = 0.0F;
                        CUDAX_CHECK(cudaEventElapsedTime(&ms, events_[k], events_[k + 1]));
                        phase_ms_[cell_][k] += ms;
                    }
                }
                std::fill(std::begin(marked_), std::end(marked_), false);
            }

            cudaStream_t                          stream_ = nullptr;
            cublasHandle_t                        blas_   = nullptr;
            usize                                 budget_; // doubles in arena_
            cudax::DeviceBuf<f64>                 arena_;
            cudax::DeviceBuf<unsigned long long>  kept_count_;
            cudax::DeviceBuf<f64>                 res_, out_b_, out_c_; // out_b_/out_c_: the factorized B/C cells' sums
            cudax::DeviceBuf<u64>                 slot_first_dev_;
            const void*                           directions_ = nullptr;
            cudax::DeviceBuf<tc::Direction>       dirs_;
            cudax::DeviceBuf<tc::Node>            nodes_;
            cudax::DeviceBuf<tc::Radial>          radials_;
            cudax::DeviceBuf<tc::Term>            terms_;
            cudax::DeviceBuf<int>                 term_first_, radial_first_, radial_count_;
            cudax::DeviceBuf<tc::Shell>           shells_b_, shells_c_;
            cudax::DeviceBuf<tc::Orbital>         orbitals_b_, orbitals_c_;
        };

        std::shared_ptr<ThreeCentreDevice> make_device() {
            try {
                if (!cudax::runtime_available()) {
                    return nullptr;
                }
                return std::make_shared<CudaThreeCentre>();
            } catch (const std::exception&) {
                return nullptr; // no usable device (or not enough memory): the host evaluator runs
            }
        }

    } // namespace

    void enable_three_centre_device() { set_three_centre_device_factory(&make_device); }

} // namespace fourier_sto::cuda

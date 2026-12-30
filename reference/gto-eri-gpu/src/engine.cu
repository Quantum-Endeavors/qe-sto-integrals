#include "engine.hpp"

#include "gto_expansion.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace gto_eri_gpu {

    namespace {

        constexpr double kPi = 3.14159265358979323846264338327950288;

        // Hermite indices (t, u, v), t + u + v <= kMaxTotalL, ordered by total order s so that
        // the table for any L is a prefix: ntuv(L) = C(L + 3, 3).
        constexpr int kMaxPairL  = 2 * kMaxL;
        constexpr int kMaxTotalL = 4 * kMaxL;
        constexpr int kMaxTuv    = (kMaxTotalL + 1) * (kMaxTotalL + 2) * (kMaxTotalL + 3) / 6; // 455
        constexpr int kDim       = kMaxTotalL + 1;

        constexpr int    kBoysTaylor = 8;
        constexpr int    kBoysCols   = kMaxTotalL + kBoysTaylor; // F_0 .. F_19 at each grid point
        constexpr double kBoysStep   = 0.05;
        constexpr int    kBoysRows   = 701; // T_g = 0 .. 35

        constexpr int kTile = 4; // per thread: 4 ket components x 4 bra Hermite indices

        constexpr int ntuv(int L) { return (L + 1) * (L + 2) * (L + 3) / 6; }
        constexpr int ncart(int l) { return (l + 1) * (l + 2) / 2; }

        // order_start[s] = first index of total order s.
        __constant__ int c_order_start[kMaxTotalL + 2];

        void check(cudaError_t e, const char* what) {
            if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
        }

        struct HermiteTables {
            std::vector<std::array<int, 3>> tuv;   // index -> (t, u, v)
            std::vector<int>                idx3;  // (t * kDim + u) * kDim + v -> index
            std::vector<int>                rec;   // packed recursion source per index (see hermite_R)
            std::array<int, kMaxTotalL + 2> order_start{};

            HermiteTables() : idx3(static_cast<size_t>(kDim * kDim * kDim), -1) {
                for (int s = 0; s <= kMaxTotalL; ++s) {
                    order_start[static_cast<size_t>(s)] = static_cast<int>(tuv.size());
                    for (int t = s; t >= 0; --t)
                        for (int u = s - t; u >= 0; --u) {
                            const int v = s - t - u;
                            idx3[static_cast<size_t>((t * kDim + u) * kDim + v)] = static_cast<int>(tuv.size());
                            tuv.push_back({t, u, v});
                        }
                }
                order_start[kMaxTotalL + 1] = static_cast<int>(tuv.size());
                // R^n_tuv = X R^(n+1)_(t-1)uv + (t-1) R^(n+1)_(t-2)uv, first non-zero of t, u, v
                // (the original CPU implementation's choice). Packed: src1 | src2 << 10 | dir << 20 | mult << 22.
                rec.assign(tuv.size(), 0);
                for (size_t e = 1; e < tuv.size(); ++e) {
                    auto       h   = tuv[e];
                    const int  dir = h[0] > 0 ? 0 : (h[1] > 0 ? 1 : 2);
                    const int  mult = h[static_cast<size_t>(dir)] - 1;
                    auto       h1 = h, h2 = h;
                    h1[static_cast<size_t>(dir)] -= 1;
                    h2[static_cast<size_t>(dir)] -= 2;
                    const int src1 = index(h1[0], h1[1], h1[2]);
                    const int src2 = mult > 0 ? index(h2[0], h2[1], h2[2]) : 0;
                    rec[e]         = src1 | (src2 << 10) | (dir << 20) | (mult << 22);
                }
            }

            [[nodiscard]] int index(int t, int u, int v) const { return idx3[static_cast<size_t>((t * kDim + u) * kDim + v)]; }
        };

        const HermiteTables& hermite_tables() {
            static const HermiteTables tables;
            return tables;
        }

        // ---- device helpers --------------------------------------------------------------------

        // F_0 .. F_L at T: Taylor table + downward recursion below 35, the original CPU implementation's upward
        // recursion from erf above.
        __device__ void boys_dev(int L, double T, double* F, const double* __restrict__ table) {
            const double e = exp(-T);
            if (T < 35.0) {
                const int     g   = __double2int_rn(T / kBoysStep);
                const double  d   = T - g * kBoysStep;
                const double* row = table + g * kBoysCols + L;
                double        s = 0.0, term = 1.0;
#pragma unroll
                for (int k = 0; k < kBoysTaylor; ++k) {
                    s += row[k] * term;
                    term *= -d / (k + 1);
                }
                F[L] = s;
                for (int n = L; n > 0; --n) F[n - 1] = (2.0 * T * F[n] + e) / (2.0 * n - 1.0);
            } else {
                F[0] = 0.5 * sqrt(kPi / T) * erf(sqrt(T));
                for (int n = 0; n < L; ++n) F[n + 1] = ((2.0 * n + 1.0) * F[n] - e) / (2.0 * T);
            }
        }

        // Hermite R_tuv (n = 0) for t+u+v <= L, in place: R holds R^(n+1) for orders <= L-n-1
        // and becomes R^(n), order by order from the top (an order-s entry only reads orders
        // s-1 and s-2, which still hold R^(n+1)). Fp[n] = pref (-2 alpha)^n F_n.
        // lanes = 1: serial; 32: one warp, entries of one order in parallel.
        __device__ void hermite_R(int L, double X, double Y, double Z, const double* Fp, double* R, const int* __restrict__ rec,
                                  int lane, int lanes) {
            if (lane == 0) R[0] = Fp[L];
            if (lanes > 1) __syncwarp();
            for (int n = L - 1; n >= 0; --n) {
                for (int s = L - n; s >= 1; --s) {
                    const int end = c_order_start[s + 1];
                    for (int e = c_order_start[s] + lane; e < end; e += lanes) {
                        const int    pk   = __ldg(rec + e);
                        const int    src1 = pk & 1023, src2 = (pk >> 10) & 1023, dir = (pk >> 20) & 3, mult = pk >> 22;
                        const double x    = dir == 0 ? X : (dir == 1 ? Y : Z);
                        double       r    = x * R[src1];
                        if (mult > 0) r += mult * R[src2];
                        R[e] = r;
                    }
                    if (lanes > 1) __syncwarp();
                }
                if (lane == 0) R[0] = Fp[n];
                if (lanes > 1) __syncwarp();
            }
        }

        // ---- primitive pairs ---------------------------------------------------------------------

        struct PairArgs {
            int                   la, lb, na, nb;
            const double*         exp_a;
            const double*         w_a;
            const double*         exp_b;
            const double*         w_b;
            const double*         S_a; // (2la+1) x ncart(la), radial normalization included
            const double*         S_b;
            const int*            cart_a; // ncart(la) x 3
            const int*            cart_b;
            double                A[3], B[3];
            const int*            tuv; // kMaxTuv x 3
            int                   ket;  // 1: layout [prim][e][c], c padded to ncp, signed (-1)^(t+u+v)
            int                   ncp;
            double*               p;
            double*               P;
            double*               coef;
        };

        __global__ void build_pairs_kernel(PairArgs a) {
            const int ip = blockIdx.x;
            const int ga = ip / a.nb, gb = ip % a.nb;
            const double ea = a.exp_a[ga], eb = a.exp_b[gb];
            const double p  = ea + eb;
            __shared__ double E[3][kMaxL + 1][kMaxL + 1][kMaxPairL + 2];
            __shared__ double sh_pref;
            for (int i = threadIdx.x; i < 3 * (kMaxL + 1) * (kMaxL + 1) * (kMaxPairL + 2); i += blockDim.x) (&E[0][0][0][0])[i] = 0.0;
            __syncthreads();
            if (threadIdx.x < 3) {
                // McMurchie-Davidson E^(ij)_t for direction d (the original CPU implementation's hermite_e).
                const int    d  = threadIdx.x;
                const double Pd = (ea * a.A[d] + eb * a.B[d]) / p;
                const double PA = Pd - a.A[d], PB = Pd - a.B[d];
                const double half_p = 0.5 / p;
                E[d][0][0][0] = 1.0;
                for (int i = 0; i <= a.la; ++i)
                    for (int j = 0; j <= a.lb; ++j) {
                        if (i == 0 && j == 0) continue;
                        const bool   from_i = i > 0;
                        const int    pi = from_i ? i - 1 : i, pj = from_i ? j : j - 1;
                        const double X = from_i ? PA : PB;
                        for (int t = 0; t <= i + j; ++t) {
                            double v = X * E[d][pi][pj][t] + (t + 1) * E[d][pi][pj][t + 1];
                            if (t > 0) v += half_p * E[d][pi][pj][t - 1];
                            E[d][i][j][t] = v;
                        }
                    }
                a.P[ip * 3 + d] = Pd;
                if (d == 0) {
                    double AB2 = 0.0;
                    for (int k = 0; k < 3; ++k) AB2 += (a.A[k] - a.B[k]) * (a.A[k] - a.B[k]);
                    sh_pref  = a.w_a[ga] * a.w_b[gb] * exp(-ea * eb / p * AB2);
                    a.p[ip] = p;
                }
            }
            __syncthreads();
            const int L = a.la + a.lb, nt = ntuv(L), mb_n = 2 * a.lb + 1, ncomp = (2 * a.la + 1) * mb_n;
            const int nca = ncart(a.la), ncb = ncart(a.lb);
            for (int o = threadIdx.x; o < ncomp * nt; o += blockDim.x) {
                const int comp = o / nt, e = o % nt;
                const int ma = comp / mb_n, mb = comp % mb_n;
                const int t = a.tuv[3 * e], u = a.tuv[3 * e + 1], v = a.tuv[3 * e + 2];
                double    sum = 0.0;
                for (int ca = 0; ca < nca; ++ca) {
                    const double sa = a.S_a[ma * nca + ca];
                    if (sa == 0.0) continue;
                    const int ia = a.cart_a[3 * ca], ja = a.cart_a[3 * ca + 1], ka = a.cart_a[3 * ca + 2];
                    for (int cb = 0; cb < ncb; ++cb) {
                        const double sb = a.S_b[mb * ncb + cb];
                        if (sb == 0.0) continue;
                        const int ib = a.cart_b[3 * cb], jb = a.cart_b[3 * cb + 1], kb = a.cart_b[3 * cb + 2];
                        if (t > ia + ib || u > ja + jb || v > ka + kb) continue;
                        sum += sa * sb * E[0][ia][ib][t] * E[1][ja][jb][u] * E[2][ka][kb][v];
                    }
                }
                const double val = sh_pref * sum;
                if (a.ket) {
                    const double sign = ((t + u + v) & 1) ? -1.0 : 1.0;
                    a.coef[(static_cast<size_t>(ip) * nt + e) * a.ncp + comp] = sign * val;
                } else {
                    a.coef[(static_cast<size_t>(ip) * ncomp + comp) * nt + e] = val;
                }
            }
        }

        // Q_i = sqrt(max over components of |(ab|ab)|) for each primitive pair.
        __global__ void schwarz_kernel(int L, int ncomp, int ncp, int ket, const double* __restrict__ pp,
                                       const double* __restrict__ coef, const int* __restrict__ rec, const int* __restrict__ idx3,
                                       const int* __restrict__ tuv, double* Q) {
            const int ip = blockIdx.x;
            const int L2 = 2 * L, nt = ntuv(L);
            __shared__ double R[kMaxTuv];
            __shared__ double Fp[kMaxTotalL + 1];
            __shared__ double best[256];
            const double p = pp[ip];
            if (threadIdx.x == 0) {
                // P = Q, p = q: T = 0, F_n(0) = 1/(2n+1), alpha = p/2.
                const double pref = 2.0 * pow(kPi, 2.5) / (p * p * sqrt(2.0 * p));
                double       f    = pref;
                for (int n = 0; n <= L2; ++n) {
                    Fp[n] = f / (2.0 * n + 1.0);
                    f *= -p;
                }
            }
            __syncthreads();
            if (threadIdx.x < 32) hermite_R(L2, 0.0, 0.0, 0.0, Fp, R, rec, threadIdx.x, 32);
            __syncthreads();
            auto at = [&](int comp, int e) -> double {
                if (ket) {
                    const double sign = ((tuv[3 * e] + tuv[3 * e + 1] + tuv[3 * e + 2]) & 1) ? -1.0 : 1.0;
                    return sign * coef[(static_cast<size_t>(ip) * nt + e) * ncp + comp];
                }
                return coef[(static_cast<size_t>(ip) * ncomp + comp) * nt + e];
            };
            double my = 0.0;
            for (int comp = threadIdx.x; comp < ncomp; comp += blockDim.x) {
                double val = 0.0;
                for (int e1 = 0; e1 < nt; ++e1) {
                    const double c1 = at(comp, e1);
                    if (c1 == 0.0) continue;
                    double inner = 0.0;
                    for (int e2 = 0; e2 < nt; ++e2) {
                        const int    t = tuv[3 * e1] + tuv[3 * e2], u = tuv[3 * e1 + 1] + tuv[3 * e2 + 1],
                                  v = tuv[3 * e1 + 2] + tuv[3 * e2 + 2];
                        const double sign = ((tuv[3 * e2] + tuv[3 * e2 + 1] + tuv[3 * e2 + 2]) & 1) ? -1.0 : 1.0;
                        inner += sign * at(comp, e2) * R[idx3[(t * kDim + u) * kDim + v]];
                    }
                    val += c1 * inner;
                }
                my = fmax(my, fabs(val));
            }
            best[threadIdx.x] = my;
            __syncthreads();
            for (int s = blockDim.x / 2; s > 0; s >>= 1) {
                if (threadIdx.x < s) best[threadIdx.x] = fmax(best[threadIdx.x], best[threadIdx.x + s]);
                __syncthreads();
            }
            if (threadIdx.x == 0) Q[ip] = sqrt(best[0]);
        }

        // ---- the primitive-quartet contraction -----------------------------------------------------

        struct ContractArgs {
            int L, nb_tuv, nk_tuv, nR, nck, ncp, n_atiles, tiles_per_bra, Bi, Tk, warp_R;
            int n_bra, n_ket;
            double screen_tol;
            double omega2; // omega^2 of the long-range operator, 0 for 1/r
            const double* bp;
            const double* bP;
            const double* Qb; // sorted, descending
            const int*    bra_order;
            const double* kp;
            const double* kP;
            const double* kcoef; // [prim][e][c], signed, c padded to ncp
            const double* Qk;    // sorted, descending
            const int*    ket_order;
            const short4* sidx; // [atile][b]: R index of (a0 + j) + b, j = 0..3
            const double* boys;
            const int*    rec;
            double*       W; // [bra position][c][a]
            unsigned long long* counter;
        };

        __global__ void contract_kernel(ContractArgs a) {
            extern __shared__ double smem[];
            const int nq   = a.Bi * a.Tk;
            double*   Rbuf = smem;
            double*   Fp   = Rbuf + static_cast<size_t>(nq) * a.nR;
            short4*   sidx = reinterpret_cast<short4*>(Fp + static_cast<size_t>(nq) * (a.L + 1));
            int*      act  = reinterpret_cast<int*>(sidx + a.n_atiles * a.nk_tuv);
            double*   PQ   = reinterpret_cast<double*>(act + nq + (nq & 1)); // 3 per quartet

            for (int i = threadIdx.x; i < a.n_atiles * a.nk_tuv; i += blockDim.x) sidx[i] = a.sidx[i];

            const int  i_base = blockIdx.x * a.Bi;
            const int  tt     = threadIdx.x;
            const bool has    = tt < a.Bi * a.tiles_per_bra;
            const int  il     = has ? tt / a.tiles_per_bra : 0;
            const int  rem    = has ? tt % a.tiles_per_bra : 0;
            const int  ct = rem / a.n_atiles, at = rem % a.n_atiles;
            const int  c0 = ct * kTile, a0 = at * kTile;
            const bool mine   = has && i_base + il < a.n_bra;

            double acc[kTile * kTile];
#pragma unroll
            for (int j = 0; j < kTile * kTile; ++j) acc[j] = 0.0;

            const double       Qfirst = a.Qb[i_base];
            unsigned long long count  = 0;
            const int          lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nwarps = (blockDim.x + 31) >> 5;

            for (int k0 = 0; k0 < a.n_ket; k0 += a.Tk) {
                if (Qfirst * a.Qk[k0] < a.screen_tol) break; // uniform: kets sorted descending
                __syncthreads();
                // Boys values and prefactors, one thread per quartet.
                for (int q = threadIdx.x; q < nq; q += blockDim.x) {
                    const int ib = i_base + q / a.Tk, ik = k0 + q % a.Tk;
                    const bool ok = ib < a.n_bra && ik < a.n_ket && a.Qb[ib] * a.Qk[ik] >= a.screen_tol;
                    act[q]        = ok;
                    if (!ok) continue;
                    ++count;
                    const int    bi = a.bra_order[ib], ki = a.ket_order[ik];
                    const double p = a.bp[bi], qq = a.kp[ki];
                    double       alpha = p * qq / (p + qq);
                    const double X = a.bP[3 * bi] - a.kP[3 * ki], Y = a.bP[3 * bi + 1] - a.kP[3 * ki + 1],
                                 Z = a.bP[3 * bi + 2] - a.kP[3 * ki + 2];
                    PQ[3 * q] = X;
                    PQ[3 * q + 1] = Y;
                    PQ[3 * q + 2] = Z;
                    double* F = Fp + q * (a.L + 1);
                    double f = 2.0 * pow(kPi, 2.5) / (p * qq * sqrt(p + qq));
                    if (a.omega2 > 0.0) {
                        const double attenuation = a.omega2 / (alpha + a.omega2);
                        alpha *= attenuation;
                        f *= sqrt(attenuation);
                    }
                    boys_dev(a.L, alpha * (X * X + Y * Y + Z * Z), F, a.boys);
                    for (int n = 0; n <= a.L; ++n) {
                        F[n] *= f;
                        f *= -2.0 * alpha;
                    }
                }
                __syncthreads();
                if (a.warp_R) {
                    for (int q = warp; q < nq; q += nwarps)
                        if (act[q])
                            hermite_R(a.L, PQ[3 * q], PQ[3 * q + 1], PQ[3 * q + 2], Fp + q * (a.L + 1), Rbuf + static_cast<size_t>(q) * a.nR,
                                      a.rec, lane, 32);
                } else {
                    for (int q = threadIdx.x; q < nq; q += blockDim.x)
                        if (act[q])
                            hermite_R(a.L, PQ[3 * q], PQ[3 * q + 1], PQ[3 * q + 2], Fp + q * (a.L + 1), Rbuf + static_cast<size_t>(q) * a.nR,
                                      a.rec, 0, 1);
                }
                __syncthreads();
                if (mine) {
                    const short4* sid = sidx + at * a.nk_tuv;
                    for (int kl = 0; kl < a.Tk; ++kl) {
                        const int q = il * a.Tk + kl;
                        if (!act[q]) continue;
                        const double* ck = a.kcoef + static_cast<size_t>(a.ket_order[k0 + kl]) * a.nk_tuv * a.ncp + c0;
                        const double* Rq = Rbuf + static_cast<size_t>(q) * a.nR;
                        for (int b = 0; b < a.nk_tuv; ++b) {
                            const double2 c01 = __ldg(reinterpret_cast<const double2*>(ck + b * a.ncp));
                            const double2 c23 = __ldg(reinterpret_cast<const double2*>(ck + b * a.ncp + 2));
                            const short4  id  = sid[b];
                            const double  r[kTile] = {Rq[id.x], Rq[id.y], Rq[id.z], Rq[id.w]};
                            const double  c[kTile] = {c01.x, c01.y, c23.x, c23.y};
#pragma unroll
                            for (int ci = 0; ci < kTile; ++ci)
#pragma unroll
                                for (int ai = 0; ai < kTile; ++ai) acc[ci * kTile + ai] = fma(c[ci], r[ai], acc[ci * kTile + ai]);
                        }
                    }
                }
            }
            if (mine) {
                const size_t base = static_cast<size_t>(i_base + il) * a.nck;
#pragma unroll
                for (int ci = 0; ci < kTile; ++ci) {
                    const int c = c0 + ci;
                    if (c >= a.nck) continue;
#pragma unroll
                    for (int ai = 0; ai < kTile; ++ai) {
                        const int e = a0 + ai;
                        if (e < a.nb_tuv) a.W[(base + c) * a.nb_tuv + e] = acc[ci * kTile + ai];
                    }
                }
            }
            if (count) atomicAdd(a.counter, count);
        }

        // I[b][c] = sum_i sum_a C^bra_i[b][a] W_i[c][a], in a fixed order (Kahan per thread, then
        // a fixed tree), one block per output.
        __global__ void reduce_kernel(int ncb, int nck, int nb_tuv, int n_bra, const int* __restrict__ bra_order,
                                      const double* __restrict__ bcoef, const double* __restrict__ W, double* I) {
            const int b = blockIdx.x / nck, c = blockIdx.x % nck;
            __shared__ double part[256];
            double            s = 0.0, comp = 0.0;
            const long long   total = static_cast<long long>(n_bra) * nb_tuv;
            for (long long j = threadIdx.x; j < total; j += blockDim.x) {
                const int    ib = static_cast<int>(j / nb_tuv), e = static_cast<int>(j % nb_tuv);
                const double term = bcoef[(static_cast<size_t>(bra_order[ib]) * ncb + b) * nb_tuv + e] *
                                    W[(static_cast<size_t>(ib) * nck + c) * nb_tuv + e];
                const double y = term - comp;
                const double t = s + y;
                comp           = (t - s) - y;
                s              = t;
            }
            part[threadIdx.x] = s;
            __syncthreads();
            for (int k = blockDim.x / 2; k > 0; k >>= 1) {
                if (threadIdx.x < k) part[threadIdx.x] += part[threadIdx.x + k];
                __syncthreads();
            }
            if (threadIdx.x == 0) I[blockIdx.x] = part[0];
        }

        // ---- host helpers -------------------------------------------------------------------------

        double radial_norm(int n, double zeta) {
            return std::exp((n + 0.5) * std::log(2.0 * zeta) - 0.5 * std::lgamma(2.0 * n + 1.0));
        }

        std::vector<std::array<int, 3>> cart_list(int l) {
            std::vector<std::array<int, 3>> out;
            for (int i = l; i >= 0; --i)
                for (int j = l - i; j >= 0; --j) out.push_back({i, j, l - i - j});
            return out;
        }

        // (2l+1) x ncart(l): the real solid harmonics in the degree-l monomials, normalized.
        std::vector<double> sph_to_cart(const Shell& s) {
            const auto cart = cart_list(s.l);
            std::vector<double> S(static_cast<size_t>((2 * s.l + 1) * ncart(s.l)), 0.0);
            const double norm = radial_norm(s.n, s.zeta);
            for (int m = -s.l; m <= s.l; ++m)
                for (const auto& mono : gto_eri::real_solid_harmonic(s.l, m)) {
                    const auto it = std::find(cart.begin(), cart.end(), std::array<int, 3>{mono.i, mono.j, mono.k});
                    if (it == cart.end()) throw std::logic_error("solid harmonic is not homogeneous");
                    S[static_cast<size_t>((m + s.l) * ncart(s.l) + (it - cart.begin()))] += norm * mono.c;
                }
            return S;
        }

        template <class T>
        struct DeviceBuffer {
            T*     ptr = nullptr;
            size_t cap = 0;
            void   reserve(size_t n) {
                if (n <= cap) return;
                if (ptr) cudaFree(ptr);
                cap = std::max(n, cap + cap / 2);
                check(cudaMalloc(&ptr, cap * sizeof(T)), "cudaMalloc");
            }
            ~DeviceBuffer() {
                if (ptr) cudaFree(ptr);
            }
        };

    } // namespace

    void validate(const Shell& s) {
        if (s.n < 1) throw std::invalid_argument("n must be >= 1");
        if (s.l < 0 || s.l >= s.n) throw std::invalid_argument("l must satisfy 0 <= l < n");
        if (s.l > kMaxL) throw std::invalid_argument("l must be <= " + std::to_string(kMaxL) + " on the GPU");
        if (!(s.zeta > 0.0) || !std::isfinite(s.zeta)) throw std::invalid_argument("zeta must be greater than 0");
        for (double c : s.center)
            if (!std::isfinite(c)) throw std::invalid_argument("center must be finite");
    }

    struct Engine::Impl {
        int          device = 0;
        cudaStream_t stream = nullptr;
        int          smem_optin = 48 * 1024;
        int          n_sm       = 80;

        DeviceBuffer<double> d_boys, d_exp[4], d_w[4], d_S[4];
        DeviceBuffer<int>    d_cart[4], d_rec, d_idx3, d_tuv;
        DeviceBuffer<double> d_bp, d_bP, d_bcoef, d_kp, d_kP, d_kcoef, d_Qb, d_Qk, d_Qb_sorted, d_Qk_sorted, d_W, d_I;
        DeviceBuffer<int>    d_bra_order, d_ket_order;
        DeviceBuffer<short4> d_sidx;
        DeviceBuffer<unsigned long long> d_counter;

        std::map<std::pair<int, int>, std::vector<short4>> sidx_cache;

        explicit Impl(int dev) : device(dev) {
            check(cudaSetDevice(device), "cudaSetDevice");
            check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
            cudaDeviceProp prop{};
            check(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
            smem_optin = static_cast<int>(prop.sharedMemPerBlockOptin);
            n_sm       = prop.multiProcessorCount;
            check(cudaFuncSetAttribute(contract_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_optin),
                  "cudaFuncSetAttribute");

            const HermiteTables& ht = hermite_tables();
            check(cudaMemcpyToSymbol(c_order_start, ht.order_start.data(), sizeof(int) * ht.order_start.size()), "order_start");
            upload(d_rec, ht.rec);
            upload(d_idx3, ht.idx3);
            std::vector<int> tuv_flat;
            for (const auto& h : ht.tuv) tuv_flat.insert(tuv_flat.end(), h.begin(), h.end());
            upload(d_tuv, tuv_flat);

            std::vector<double> boys(static_cast<size_t>(kBoysRows * kBoysCols));
            for (int g = 0; g < kBoysRows; ++g) gto_eri::boys(kBoysCols - 1, g * kBoysStep, &boys[static_cast<size_t>(g * kBoysCols)]);
            upload(d_boys, boys);
            d_counter.reserve(1);
            check(cudaStreamSynchronize(stream), "init");
        }

        ~Impl() {
            if (stream) cudaStreamDestroy(stream);
        }

        template <class T>
        void upload(DeviceBuffer<T>& buf, const std::vector<T>& host) {
            buf.reserve(std::max<size_t>(host.size(), 1));
            if (!host.empty())
                check(cudaMemcpyAsync(buf.ptr, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice, stream), "upload");
            // host vectors may go out of scope: make the copy complete before returning
            check(cudaStreamSynchronize(stream), "upload sync");
        }

        const std::vector<short4>& sum_index(int Lb, int Lk) {
            auto it = sidx_cache.find({Lb, Lk});
            if (it != sidx_cache.end()) return it->second;
            const HermiteTables& ht      = hermite_tables();
            const int            nb      = ntuv(Lb), nk = ntuv(Lk);
            const int            n_atile = (nb + kTile - 1) / kTile;
            std::vector<short4>  out(static_cast<size_t>(n_atile * nk));
            for (int at = 0; at < n_atile; ++at)
                for (int b = 0; b < nk; ++b) {
                    short v[kTile];
                    for (int j = 0; j < kTile; ++j) {
                        const int e = at * kTile + j;
                        if (e >= nb) {
                            v[j] = 0;
                            continue;
                        }
                        const auto& ha = ht.tuv[static_cast<size_t>(e)];
                        const auto& hb = ht.tuv[static_cast<size_t>(b)];
                        v[j]           = static_cast<short>(ht.index(ha[0] + hb[0], ha[1] + hb[1], ha[2] + hb[2]));
                    }
                    out[static_cast<size_t>(at * nk + b)] = make_short4(v[0], v[1], v[2], v[3]);
                }
            return sidx_cache.emplace(std::make_pair(Lb, Lk), std::move(out)).first->second;
        }

        // Pair table for shells (s, t) into (p, P, coef); Schwarz factors into Q.
        void build_pairs(const std::array<Shell, 4>& sh, const std::array<gto_eri::RadialExpansion, 4>& ex, int s, int t, bool ket,
                         int ncp, DeviceBuffer<double>& p, DeviceBuffer<double>& P, DeviceBuffer<double>& coef,
                         DeviceBuffer<double>& Q) {
            const int    na = static_cast<int>(ex[static_cast<size_t>(s)].exponents.size());
            const int    nb = static_cast<int>(ex[static_cast<size_t>(t)].exponents.size());
            const int    np = na * nb;
            const int    la = sh[static_cast<size_t>(s)].l, lb = sh[static_cast<size_t>(t)].l;
            const int    ncomp = (2 * la + 1) * (2 * lb + 1), nt = ntuv(la + lb);
            const size_t ncoef = static_cast<size_t>(np) * nt * (ket ? ncp : ncomp);
            p.reserve(static_cast<size_t>(np));
            P.reserve(static_cast<size_t>(np) * 3);
            coef.reserve(ncoef);
            Q.reserve(static_cast<size_t>(np));
            if (ket) check(cudaMemsetAsync(coef.ptr, 0, ncoef * sizeof(double), stream), "memset");

            PairArgs a{};
            a.la = la;
            a.lb = lb;
            a.na = na;
            a.nb = nb;
            a.exp_a  = d_exp[s].ptr;
            a.w_a    = d_w[s].ptr;
            a.exp_b  = d_exp[t].ptr;
            a.w_b    = d_w[t].ptr;
            a.S_a    = d_S[s].ptr;
            a.S_b    = d_S[t].ptr;
            a.cart_a = d_cart[s].ptr;
            a.cart_b = d_cart[t].ptr;
            for (int d = 0; d < 3; ++d) {
                a.A[d] = sh[static_cast<size_t>(s)].center[static_cast<size_t>(d)];
                a.B[d] = sh[static_cast<size_t>(t)].center[static_cast<size_t>(d)];
            }
            a.tuv  = d_tuv.ptr;
            a.ket  = ket ? 1 : 0;
            a.ncp  = ncp;
            a.p    = p.ptr;
            a.P    = P.ptr;
            a.coef = coef.ptr;
            build_pairs_kernel<<<np, 128, 0, stream>>>(a);
            check(cudaGetLastError(), "build_pairs_kernel");
            schwarz_kernel<<<np, 64, 0, stream>>>(la + lb, ncomp, ncp, ket ? 1 : 0, p.ptr, coef.ptr, d_rec.ptr, d_idx3.ptr, d_tuv.ptr,
                                                  Q.ptr);
            check(cudaGetLastError(), "schwarz_kernel");
        }

        std::vector<double> run_level(const std::array<Shell, 4>& sh, double h, const Options& opt, LevelStats* stats) {
            const auto start = std::chrono::steady_clock::now();
            std::array<gto_eri::RadialExpansion, 4> ex;
            for (size_t s = 0; s < 4; ++s) {
                // The expansion must resolve the tightest function on the same centre (see expand_radial).
                double zeta_cusp = sh[s].zeta;
                for (const Shell& o : sh)
                    if (o.center == sh[s].center) zeta_cusp = std::max(zeta_cusp, o.zeta);
                ex[s] = gto_eri::expand_radial(sh[s].n - 1 - sh[s].l, sh[s].zeta, h, zeta_cusp);
                upload(d_exp[s], ex[s].exponents);
                upload(d_w[s], ex[s].weights);
                upload(d_S[s], sph_to_cart(sh[s]));
                std::vector<int> cart;
                for (const auto& c : cart_list(sh[s].l)) cart.insert(cart.end(), c.begin(), c.end());
                upload(d_cart[s], cart);
            }
            const int la = sh[0].l, lb = sh[1].l, lc = sh[2].l, ld = sh[3].l;
            const int Lb = la + lb, Lk = lc + ld, L = Lb + Lk;
            const int ncb = (2 * la + 1) * (2 * lb + 1), nck = (2 * lc + 1) * (2 * ld + 1);
            const int nb_tuv = ntuv(Lb), nk_tuv = ntuv(Lk), nR = ntuv(L);
            const int n_ctiles = (nck + kTile - 1) / kTile, ncp = n_ctiles * kTile;
            const int n_atiles = (nb_tuv + kTile - 1) / kTile;

            build_pairs(sh, ex, 0, 1, false, 0, d_bp, d_bP, d_bcoef, d_Qb);
            build_pairs(sh, ex, 2, 3, true, ncp, d_kp, d_kP, d_kcoef, d_Qk);

            const int npb = static_cast<int>(ex[0].exponents.size() * ex[1].exponents.size());
            const int npk = static_cast<int>(ex[2].exponents.size() * ex[3].exponents.size());
            std::vector<double> Qb(static_cast<size_t>(npb)), Qk(static_cast<size_t>(npk));
            check(cudaMemcpyAsync(Qb.data(), d_Qb.ptr, Qb.size() * sizeof(double), cudaMemcpyDeviceToHost, stream), "Qb");
            check(cudaMemcpyAsync(Qk.data(), d_Qk.ptr, Qk.size() * sizeof(double), cudaMemcpyDeviceToHost, stream), "Qk");
            check(cudaStreamSynchronize(stream), "schwarz sync");

            auto sorted = [](const std::vector<double>& Q, double floor) {
                std::vector<int> idx;
                for (int i = 0; i < static_cast<int>(Q.size()); ++i)
                    if (Q[static_cast<size_t>(i)] > 0.0 && Q[static_cast<size_t>(i)] >= floor) idx.push_back(i);
                std::sort(idx.begin(), idx.end(), [&](int x, int y) {
                    const double qx = Q[static_cast<size_t>(x)], qy = Q[static_cast<size_t>(y)];
                    return qx != qy ? qx > qy : x < y;
                });
                return idx;
            };
            std::vector<int>    ket_order = sorted(Qk, 0.0);
            const double        qk_max    = ket_order.empty() ? 0.0 : Qk[static_cast<size_t>(ket_order[0])];
            std::vector<int>    bra_order = qk_max > 0.0 ? sorted(Qb, opt.screen_tol / qk_max) : std::vector<int>{};
            std::vector<double> out(static_cast<size_t>(ncb * nck), 0.0);
            long long           quartets = 0;

            if (!bra_order.empty() && !ket_order.empty()) {
                std::vector<double> Qbs, Qks;
                for (int i : bra_order) Qbs.push_back(Qb[static_cast<size_t>(i)]);
                for (int i : ket_order) Qks.push_back(Qk[static_cast<size_t>(i)]);
                upload(d_bra_order, bra_order);
                upload(d_ket_order, ket_order);
                upload(d_Qb_sorted, Qbs);
                upload(d_Qk_sorted, Qks);
                upload(d_sidx, sum_index(Lb, Lk));

                const int n_bra = static_cast<int>(bra_order.size()), n_ket = static_cast<int>(ket_order.size());
                const int tiles_per_bra = n_ctiles * n_atiles;
                int       Bi = std::clamp(512 / tiles_per_bra, 1, 64);
                // enough blocks to fill the device
                Bi = std::max(1, std::min(Bi, (n_bra + 4 * n_sm - 1) / (4 * n_sm)));
                const int  warp_R  = L > 4 ? 1 : 0;
                const long r_bytes = std::max<long>(opt.r_bytes, 8L * (nR + L + 4) * Bi);
                int        Tk      = static_cast<int>(std::clamp<long>(r_bytes / (8L * (nR + L + 1 + 3) * Bi), 1, 64));
                auto smem_for = [&](int bi, int tk) {
                    const long nq = static_cast<long>(bi) * tk;
                    return 8L * nq * (nR + L + 1) + 8L * n_atiles * nk_tuv + 4L * (nq + (nq & 1)) + 8L * 3 * nq;
                };
                while (smem_for(Bi, Tk) > smem_optin && Tk > 1) --Tk;
                while (smem_for(Bi, Tk) > smem_optin && Bi > 1) --Bi;
                if (smem_for(Bi, Tk) > smem_optin) throw std::runtime_error("contraction does not fit in shared memory");
                int threads = std::max(32, ((Bi * tiles_per_bra + 31) / 32) * 32);
                if (warp_R) threads = std::max(threads, std::min(32 * Bi * Tk, 256));

                d_W.reserve(static_cast<size_t>(n_bra) * nck * nb_tuv);
                d_I.reserve(static_cast<size_t>(ncb * nck));
                check(cudaMemsetAsync(d_counter.ptr, 0, sizeof(unsigned long long), stream), "memset counter");

                ContractArgs a{};
                a.L = L;
                a.nb_tuv = nb_tuv;
                a.nk_tuv = nk_tuv;
                a.nR = nR;
                a.nck = nck;
                a.ncp = ncp;
                a.n_atiles = n_atiles;
                a.tiles_per_bra = tiles_per_bra;
                a.Bi = Bi;
                a.Tk = Tk;
                a.warp_R = warp_R;
                a.n_bra = n_bra;
                a.n_ket = n_ket;
                a.screen_tol = opt.screen_tol;
                a.omega2 = opt.omega * opt.omega;
                a.bp = d_bp.ptr;
                a.bP = d_bP.ptr;
                a.Qb = d_Qb_sorted.ptr;
                a.bra_order = d_bra_order.ptr;
                a.kp = d_kp.ptr;
                a.kP = d_kP.ptr;
                a.kcoef = d_kcoef.ptr;
                a.Qk = d_Qk_sorted.ptr;
                a.ket_order = d_ket_order.ptr;
                a.sidx = d_sidx.ptr;
                a.boys = d_boys.ptr;
                a.rec = d_rec.ptr;
                a.W = d_W.ptr;
                a.counter = d_counter.ptr;
                const int blocks = (n_bra + Bi - 1) / Bi;
                contract_kernel<<<blocks, threads, static_cast<size_t>(smem_for(Bi, Tk)), stream>>>(a);
                check(cudaGetLastError(), "contract_kernel");
                reduce_kernel<<<ncb * nck, 256, 0, stream>>>(ncb, nck, nb_tuv, n_bra, d_bra_order.ptr, d_bcoef.ptr, d_W.ptr, d_I.ptr);
                check(cudaGetLastError(), "reduce_kernel");
                unsigned long long n = 0;
                check(cudaMemcpyAsync(out.data(), d_I.ptr, out.size() * sizeof(double), cudaMemcpyDeviceToHost, stream), "I");
                check(cudaMemcpyAsync(&n, d_counter.ptr, sizeof n, cudaMemcpyDeviceToHost, stream), "counter");
                check(cudaStreamSynchronize(stream), "level sync");
                quartets = static_cast<long long>(n);
            }
            if (stats) {
                stats->h = h;
                for (size_t s = 0; s < 4; ++s) stats->gaussians[s] = static_cast<int>(ex[s].exponents.size());
                stats->quartets = quartets;
                stats->seconds  = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            }
            return out;
        }
    };

    Engine::Engine(int device) : impl_(std::make_unique<Impl>(device)) {}
    Engine::~Engine() = default;

    std::vector<double> Engine::level_values(const std::array<Shell, 4>& shells, double h, const Options& options, LevelStats* stats) {
        for (const Shell& s : shells) validate(s);
        check(cudaSetDevice(impl_->device), "cudaSetDevice");
        return impl_->run_level(shells, h, options, stats);
    }

    ShellQuartetResult Engine::compute(const std::array<Shell, 4>& shells, const Options& options) {
        for (const Shell& s : shells) validate(s);
        check(cudaSetDevice(impl_->device), "cudaSetDevice");
        const int n_levels = static_cast<int>(gto_eri::kSteps.size());
        const int last     = options.max_level < 0 ? n_levels - 1 : std::min(options.max_level, n_levels - 1);
        const int first    = std::clamp(options.start_level, 0, last);
        ShellQuartetResult r;
        for (size_t s = 0; s < 4; ++s) r.l[s] = shells[s].l;
        std::vector<double> prev;
        int                 passed = 0; // consecutive levels at which every component passed
        for (int k = first; k <= last; ++k) {
            LevelStats          st;
            std::vector<double> vals = impl_->run_level(shells, gto_eri::kSteps[static_cast<size_t>(k)], options, &st);
            r.levels.push_back(st);
            r.level = k;
            if (prev.empty()) {
                r.estimated_error.assign(vals.size(), INFINITY);
            } else {
                bool all = true;
                for (size_t c = 0; c < vals.size(); ++c) {
                    const double d       = std::abs(vals[c] - prev[c]);
                    r.estimated_error[c] = passed > 0 ? std::max(d, r.estimated_error[c]) : d;
                    if (d > std::max(options.abs_tol, options.rel_tol * std::abs(vals[c]))) all = false;
                }
                passed      = all ? passed + 1 : 0;
                r.converged = passed >= std::max(options.confirm, 1);
            }
            r.value = vals;
            if (r.converged) break;
            prev = std::move(vals);
        }
        return r;
    }

} // namespace gto_eri_gpu

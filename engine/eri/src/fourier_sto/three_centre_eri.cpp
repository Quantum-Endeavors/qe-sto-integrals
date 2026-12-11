#include "fourier_sto/three_centre_eri.hpp"

#include "fourier_sto/filon.hpp"
#include "fourier_sto/one_centre_eri.hpp"
#include "fourier_sto/threads.hpp"
#include "sto_math.hpp"
#include "three_centre_spec.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace fourier_sto {
    namespace {

        namespace tc = three_centre;
        using sto_math::log_factorial;

        constexpr usize kParallelGather = usize{1} << 20; // entries from which the final sort runs on all threads

        std::mutex               g_device_mutex;
        ThreeCentreDeviceFactory g_device_factory = nullptr;

        /** fn(i) for i < n on `threads` threads (the caller's included); rethrows the first failure. */
        template <class Fn> void parallel_for(usize n, usize threads, Fn&& fn) {
            std::atomic<usize> next{0};
            std::mutex         error_mutex;
            std::exception_ptr error;
            const auto         work = [&] {
                try {
                    for (usize i = next++; i < n; i = next++) {
                        fn(i);
                    }
                } catch (...) {
                    const std::lock_guard lock{error_mutex};
                    error = std::current_exception();
                    next  = n;
                }
            };
            vec<std::thread> pool;
            for (usize t = 1; t < std::min(threads, n); ++t) {
                pool.emplace_back(work);
            }
            work();
            for (auto& thread : pool) {
                thread.join();
            }
            if (error) {
                std::rethrow_exception(error);
            }
        }

        std::array<f64, tc::kNormRow * tc::kNormRow> norm_table() {
            std::array<f64, tc::kNormRow * tc::kNormRow> v{};
            for (int l = 0; l <= tc::kMaxBigL; ++l) {
                for (int am = 0; am <= l; ++am) {
                    v[static_cast<usize>(l * tc::kNormRow + am)] = sto_math::ylm_norm(l, am);
                }
            }
            return v;
        }

        tc::Radial make_radial(int big_l, int np, f64 alpha, f64 pre) {
            tc::Radial r{};
            r.big_l = big_l;
            r.k1    = np + 2 + big_l;
            r.k2    = np + 1 - big_l; // >= 1: L <= Np
            r.alpha = alpha;
            r.a1    = std::exp(log_factorial(r.k1) - (r.k1 + 1) * std::log(alpha));
            r.a2    = std::exp(log_factorial(r.k2) - (r.k2 + 1) * std::log(alpha));
            r.lf1   = log_factorial(r.k1);
            r.lf1p  = log_factorial(r.k1 + 1);
            r.lf2   = log_factorial(r.k2);
            r.lf2p  = log_factorial(r.k2 + 1);
            r.pre   = pre;
            return r;
        }

        struct Orbital {
            i32 index; // global orbital index
            int l, m, shell;
        };

        /** One atom's shells and orbitals. */
        struct Atom {
            f64              xyz[3]{};
            vec<tc::Shell>   shells;
            vec<Orbital>     orbitals;
            vec<tc::Orbital> spec_orbitals; // (shell, lm) per orbital
            int              lmax     = 0;
            f64              zeta_min = 1e300, zeta_max = 0.0;
        };

        Atom make_atom(const f64* xyz, std::span<const i16> n, std::span<const i16> l, std::span<const i16> m,
                       std::span<const f64> zeta, const vec<i32>& members) {
            Atom a;
            a.xyz[0] = xyz[0];
            a.xyz[1] = xyz[1];
            a.xyz[2] = xyz[2];
            for (const i32 o : members) {
                const auto i = static_cast<usize>(o);
                int        s = -1;
                for (usize k = 0; k < a.shells.size(); ++k) {
                    if (a.shells[k].n == n[i] && a.shells[k].l == l[i] && a.shells[k].zeta == zeta[i]) {
                        s = static_cast<int>(k);
                    }
                }
                if (s < 0) {
                    s              = static_cast<int>(a.shells.size());
                    const f64 norm = sto_math::sto_norm(n[i], zeta[i]);
                    a.shells.push_back(tc::Shell{n[i], l[i], zeta[i], norm, norm * std::sqrt((2.0 * l[i] + 1.0) / (2.0 * tc::kPi))});
                }
                a.orbitals.push_back(Orbital{o, l[i], m[i], s});
                a.spec_orbitals.push_back(tc::Orbital{s, tc::lm_index(l[i], m[i])});
                a.lmax     = std::max<int>(a.lmax, l[i]);
                a.zeta_min = std::min(a.zeta_min, zeta[i]);
                a.zeta_max = std::max(a.zeta_max, zeta[i]);
            }
            return a;
        }

        /**
         * The potentials of an atom's same-centre orbital pairs i <= j, grouped by shell pair, so a
         * triple can take any subset of shell pairs.
         */
        struct Potentials {
            struct OrbitalPair {
                usize         i, j;
                vec<tc::Term> terms; // radial = L, the index within the shell pair's radials
            };
            struct ShellPair {
                f64              zeta_sum;
                f64              zeta_max; // of its two shells
                int              l_sum;
                f64              v_max;   // bound on |V_ij(r)| over r and the pair's orbitals
                vec<tc::Radial>  radials; // L = 0 .. l_u + l_v
                vec<OrbitalPair> pairs;
            };
            vec<ShellPair> shell_pairs;

            explicit Potentials(const Atom& a) {
                const usize ns = a.shells.size();
                vec<int>    index(ns * ns, -1);
                for (usize s = 0; s < ns; ++s) {
                    for (usize t = s; t < ns; ++t) {
                        const tc::Shell& u = a.shells[s];
                        const tc::Shell& v = a.shells[t];
                        ShellPair        sp;
                        sp.zeta_sum = u.zeta + v.zeta;
                        sp.zeta_max = std::max(u.zeta, v.zeta);
                        sp.l_sum    = u.l + v.l;
                        // |V| <= the potential at A of the spherical density env_u env_v r^(nu+nv-2) e^-(zu+zv) r.
                        sp.v_max = 4.0 * tc::kPi * u.env * v.env
                                   * std::exp(log_factorial(u.n + v.n - 1) - (u.n + v.n) * std::log(sp.zeta_sum));
                        for (int big_l = 0; big_l <= u.l + v.l; ++big_l) {
                            sp.radials.push_back(make_radial(big_l, u.n + v.n - 2, sp.zeta_sum,
                                                             4.0 * tc::kPi / (2.0 * big_l + 1.0) * u.norm * v.norm));
                        }
                        index[s * ns + t] = index[t * ns + s] = static_cast<int>(shell_pairs.size());
                        shell_pairs.push_back(std::move(sp));
                    }
                }
                const usize no = a.orbitals.size();
                for (usize j = 0; j < no; ++j) {
                    for (usize i = 0; i <= j; ++i) {
                        const Orbital& oi = a.orbitals[i];
                        const Orbital& oj = a.orbitals[j];
                        ShellPair&     sp = shell_pairs[static_cast<usize>(
                            index[static_cast<usize>(oi.shell) * ns + static_cast<usize>(oj.shell)])];
                        OrbitalPair    op{i, j, {}};
                        for (int big_l = std::abs(oi.l - oj.l); big_l <= oi.l + oj.l; ++big_l) {
                            for (int big_m = -big_l; big_m <= big_l; ++big_m) {
                                const f64 g = real_gaunt(oi.l, oi.m, oj.l, oj.m, big_l, big_m);
                                if (g != 0.0) {
                                    op.terms.push_back(tc::Term{big_l, tc::lm_index(big_l, big_m), g});
                                }
                            }
                        }
                        sp.pairs.push_back(std::move(op));
                    }
                }
            }
        };

        // ---------------------------------------------------------------- screening

        /**
         * max over (B shell, C shell) of int env_b(|r - B|) env_c(|r - C|) d^3r, an upper bound on
         * int |phi_b phi_c| (prolate spheroidal coordinates; a bound needs no great accuracy).
         */
        f64 envelope_overlap(const Atom& b, const Atom& c) {
            const f64       R   = tc::distance(b.xyz, c.xyz);
            constexpr usize kXi = 48, kEta = 32;
            vec<f64>        gx(kXi), wx(kXi), ge(kEta), we(kEta);
            gauss_legendre(kXi, gx, wx);
            gauss_legendre(kEta, ge, we);
            f64 best = 0.0;
            for (const tc::Shell& u : b.shells) {
                for (const tc::Shell& v : c.shells) {
                    const f64 beta = 0.5 * (u.zeta + v.zeta) * R;
                    f64       sum  = 0.0;
                    for (usize i = 0; i < kXi; ++i) {
                        // xi - 1 = -ln(1 - x) / beta, x uniform on (0, 1): e^(-beta (xi - 1)) d xi = dx / beta.
                        const f64 x  = 0.5 * (gx[i] + 1.0);
                        const f64 xi = 1.0 - std::log1p(-x) / beta;
                        for (usize k = 0; k < kEta; ++k) {
                            const f64 eta = ge[k];
                            const f64 rb  = 0.5 * R * (xi + eta);
                            const f64 rc  = 0.5 * R * (xi - eta);
                            const f64 f   = tc::ipow(rb, u.n - 1) * tc::ipow(rc, v.n - 1)
                                          * std::exp(-0.5 * (u.zeta - v.zeta) * R * eta - beta);
                            sum += 0.5 * wx[i] * we[k] * f * (xi * xi - eta * eta) / beta;
                        }
                    }
                    best = std::max(best, u.env * v.env * 2.0 * tc::kPi * R * R * R / 8.0 * sum);
                }
            }
            return best;
        }

        // ---------------------------------------------------------------- one triple's spec

        std::shared_ptr<const tc::DirectionTable> direction_table(usize max_theta) {
            auto table       = std::make_shared<tc::DirectionTable>();
            table->max_theta = max_theta;
            table->first.assign(max_theta + 1, 0);
            for (usize nt = 1; nt <= max_theta; ++nt) {
                table->first[nt] = static_cast<int>(table->dirs.size());
                const usize nphi = 2 * nt;
                vec<f64>    ct(nt), wt(nt);
                gauss_legendre(nt, ct, wt);
                for (usize i = 0; i < nt; ++i) {
                    const f64 st = std::sqrt(std::max(0.0, 1.0 - ct[i] * ct[i]));
                    for (usize k = 0; k < nphi; ++k) {
                        const f64 ph = 2.0 * tc::kPi * (static_cast<f64>(k) + 0.5) / static_cast<f64>(nphi);
                        table->dirs.push_back(tc::Direction{st * std::cos(ph), st * std::sin(ph), ct[i],
                                                            wt[i] * 2.0 * tc::kPi / static_cast<f64>(nphi)});
                    }
                }
            }
            return table;
        }

        /** The selected shell pairs of A, with B and C, as an evaluator's TripleSpec; a_pairs gets the orbital pairs. */
        tc::TripleSpec make_spec(const Atom& a, const Atom& b, const Atom& c, const Potentials& pot,
                                 const vec<usize>& shell_pairs, const ThreeCentreOptions& options,
                                 const std::shared_ptr<const tc::DirectionTable>& directions,
                                 const std::array<f64, tc::kNormRow * tc::kNormRow>& norm,
                                 vec<std::pair<usize, usize>>& a_pairs) {
            tc::TripleSpec s;
            s.directions           = directions;
            s.screen               = options.screen;
            s.norm                 = norm;
            const Atom* centres[3] = {&a, &b, &c};
            f64         sep[3][3]{};
            for (int i = 0; i < 3; ++i) {
                for (int k = 0; k < 3; ++k) {
                    s.xyz[i][k] = centres[i]->xyz[k];
                }
            }
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    sep[i][j]       = tc::distance(centres[i]->xyz, centres[j]->xyz);
                    s.inv_sep[i][j] = i == j ? 0.0 : 1.0 / sep[i][j];
                }
            }
            // A potentials of the selected shell pairs.
            f64 a_zeta = 0.0;
            a_pairs.clear();
            for (const usize k : shell_pairs) {
                const Potentials::ShellPair& sp   = pot.shell_pairs[k];
                const int                    base = static_cast<int>(s.radials.size());
                s.radials.insert(s.radials.end(), sp.radials.begin(), sp.radials.end());
                for (const auto& op : sp.pairs) {
                    s.term_first.push_back(static_cast<int>(s.terms.size()));
                    s.pair_radial_first.push_back(base);
                    s.pair_radial_count.push_back(static_cast<int>(sp.radials.size()));
                    for (tc::Term t : op.terms) {
                        t.radial += base;
                        s.terms.push_back(t);
                    }
                    a_pairs.emplace_back(op.i, op.j);
                }
                a_zeta     = std::max(a_zeta, sp.zeta_sum);
                s.big_lmax = std::max(s.big_lmax, sp.l_sum);
            }
            s.term_first.push_back(static_cast<int>(s.terms.size()));
            s.shells_b   = b.shells;
            s.shells_c   = c.shells;
            s.orbitals_b = b.spec_orbitals;
            s.orbitals_c = c.spec_orbitals;
            s.lmax_b     = b.lmax;
            s.lmax_c     = c.lmax;
            f64 zeta_bc  = 0.0;
            for (const auto& sh : b.shells) {
                zeta_bc = std::max(zeta_bc, sh.zeta);
            }
            for (const auto& sh : c.shells) {
                zeta_bc = std::max(zeta_bc, sh.zeta);
            }

            // Radial nodes: Gauss-Legendre panels in ln r, from the innermost scale of any function
            // to where the c-d product is e^-70.
            const f64   zeta_max = std::max(a_zeta, zeta_bc);
            const f64   decay    = b.zeta_min + c.zeta_min;
            const usize full     = options.theta_points;
            s.becke_iterations   = options.becke_iterations;
            // Pruning: at r < d (d = the nearest other centre of the triple) the integrand about X
            // is its own functions (degree <= l_A + l_A' + l_B + l_C) times expansions of the
            // others that converge like (r/d)^L, so degree own + ln(eps)/ln(r/d) is enough there.
            const int  own_degree  = s.big_lmax + b.lmax + c.lmax;
            const auto theta_count = [&](int ci, f64 r) -> usize {
                if (options.prune_eps <= 0.0) {
                    return full;
                }
                const f64 d = std::min(sep[ci][(ci + 1) % 3], sep[ci][(ci + 2) % 3]);
                if (r >= d) {
                    return full;
                }
                const f64 degree = own_degree + std::log(options.prune_eps) / std::log(r / d);
                return std::clamp<usize>(static_cast<usize>(std::ceil((degree + 1.0) / 2.0)), std::min<usize>(4, full), full);
            };
            // A radial node whose every point would be screened out is left out: at distance r from X,
            // a point is between |r - d| and r + d from Y, and each shell's r^(n-1) e^(-zeta r) peaks
            // at (n-1)/zeta, so w env_b env_c is at most this (Becke weight <= 1).
            const auto envelope_max = [](const vec<tc::Shell>& shells, f64 lo, f64 hi) {
                f64 e = 0.0;
                for (const tc::Shell& sh : shells) {
                    const f64 d = std::clamp((sh.n - 1) / sh.zeta, lo, hi);
                    e           = std::max(e, sh.env * tc::ipow(d, sh.n - 1) * std::exp(-sh.zeta * d));
                }
                return e;
            };
            const auto node_bound = [&](int ci, f64 r, f64 wr, usize nt) {
                const tc::Direction* dirs = &directions->dirs[static_cast<usize>(directions->first[nt])];
                f64                  w    = 0.0;
                for (usize k = 0; k < 2 * nt * nt; k += 2 * nt) { // one per theta row: phi weights are equal
                    w = std::max(w, dirs[k].w);
                }
                const f64 db = sep[ci][1], dc = sep[ci][2];
                return wr * w * envelope_max(s.shells_b, std::abs(r - db), r + db) * envelope_max(s.shells_c, std::abs(r - dc), r + dc);
            };
            const usize nq = options.radial_order;
            vec<f64>    g(nq), wg(nq);
            gauss_legendre(nq, g, wg);
            u64 first = 0;
            for (int ci = 0; ci < 3; ++ci) {
                const f64   r_min  = 1e-5 / zeta_max;
                const f64   r_max  = std::max(sep[ci][(ci + 1) % 3], sep[ci][(ci + 2) % 3]) + 70.0 / decay;
                const f64   t0     = std::log(r_min), t1 = std::log(r_max);
                const usize panels = static_cast<usize>(std::ceil((t1 - t0) / options.radial_step));
                const f64   h      = (t1 - t0) / static_cast<f64>(panels);
                for (usize pnl = 0; pnl < panels; ++pnl) {
                    for (usize q = 0; q < nq; ++q) {
                        const f64   r  = std::exp(t0 + h * (static_cast<f64>(pnl) + 0.5 * (g[q] + 1.0)));
                        const usize nt = theta_count(ci, r);
                        const f64   wr = 0.5 * h * wg[q] * r * r * r; // r^2 dr = r^3 dt
                        if (node_bound(ci, r, wr, nt) < options.screen) {
                            continue;
                        }
                        tc::Node    nd{};
                        nd.centre     = ci;
                        nd.dirs_first = directions->first[nt];
                        nd.n_dirs     = static_cast<u32>(2 * nt * nt);
                        nd.r          = r;
                        nd.wr         = wr;
                        nd.first      = first;
                        first += nd.n_dirs;
                        s.nodes.push_back(nd);
                    }
                }
            }
            s.n_candidates = first;
            return s;
        }

    } // namespace

    void set_three_centre_device_factory(ThreeCentreDeviceFactory factory) {
        const std::lock_guard lock{g_device_mutex};
        g_device_factory = factory;
    }

    vec<std::shared_ptr<ThreeCentreDevice>> make_three_centre_devices(usize count) {
        const std::lock_guard                   lock{g_device_mutex};
        vec<std::shared_ptr<ThreeCentreDevice>> out;
        for (usize k = 0; k < count && g_device_factory != nullptr; ++k) {
            auto device = g_device_factory();
            if (device == nullptr) {
                break; // e.g. out of device memory: run on the ones made so far
            }
            out.push_back(std::move(device));
        }
        return out;
    }

    ThreeCentrePatch build_three_centre_patch(std::span<const i32> orbital_center_ids, std::span<const i16> n,
                                              std::span<const i16> l, std::span<const i16> m, std::span<const f64> zeta,
                                              std::span<const i32> center_ids, std::span<const f64> center_coordinates,
                                              std::span<const i32> pair_index_lut, usize n_pairs,
                                              const ThreeCentreOptions& options) {
        const auto  start    = std::chrono::steady_clock::now();
        const usize n_basis  = orbital_center_ids.size();
        const usize n_centre = center_ids.size();
        if (n.size() != n_basis || l.size() != n_basis || m.size() != n_basis || zeta.size() != n_basis
            || center_coordinates.size() != 3 * n_centre || pair_index_lut.size() != n_basis * n_basis) {
            throw std::invalid_argument("build_three_centre_patch: inconsistent array sizes");
        }
        vec<vec<i32>> by_centre(n_centre);
        vec<bool>     too_high(n_centre, false);
        for (usize i = 0; i < n_basis; ++i) {
            const auto it = std::ranges::find(center_ids, orbital_center_ids[i]);
            if (it == center_ids.end()) {
                throw std::invalid_argument("build_three_centre_patch: orbital on an unknown centre");
            }
            const usize c = static_cast<usize>(it - center_ids.begin());
            by_centre[c].push_back(static_cast<i32>(i));
            too_high[c] = too_high[c] || l[i] > kThreeCentreLmax;
        }
        vec<Atom> atoms;
        atoms.reserve(n_centre);
        for (usize c = 0; c < n_centre; ++c) {
            atoms.push_back(make_atom(&center_coordinates[3 * c], n, l, m, zeta, by_centre[c]));
        }
        vec<std::unique_ptr<Potentials>> potentials(n_centre);
        for (usize c = 0; c < n_centre; ++c) {
            if (!by_centre[c].empty() && !too_high[c]) {
                potentials[c] = std::make_unique<Potentials>(atoms[c]);
            }
        }

        // The shell pairs of A each triple evaluates: all but those the contraction already gets
        // right (keep_zeta, keep_lsum) or whose entries are provably negligible (skip_bound).
        struct Triple {
            usize      a, b, c;
            vec<usize> shell_pairs;
        };
        vec<Triple>      triples;
        ThreeCentrePatch patch;
        vec<f64>         overlap(n_centre * n_centre, -1.0); // B < C, filled on demand
        for (usize a = 0; a < n_centre; ++a) {
            if (by_centre[a].empty()) {
                continue;
            }
            for (usize b = 0; b < n_centre; ++b) {
                for (usize c = b + 1; c < n_centre; ++c) {
                    if (b == a || c == a || by_centre[b].empty() || by_centre[c].empty()) {
                        continue;
                    }
                    if (too_high[a] || too_high[b] || too_high[c]) {
                        ++patch.skipped_triples;
                        continue;
                    }
                    Triple tr{a, b, c, {}};
                    for (usize k = 0; k < potentials[a]->shell_pairs.size(); ++k) {
                        const auto& sp = potentials[a]->shell_pairs[k];
                        ++patch.shell_pairs_total;
                        const f64 zeta = std::max({sp.zeta_max, atoms[b].zeta_max, atoms[c].zeta_max});
                        if (zeta <= options.keep_zeta && sp.l_sum <= options.keep_lsum) {
                            ++patch.shell_pairs_kept;
                            continue;
                        }
                        if (options.skip_bound > 0.0 && zeta <= 16.0) {
                            f64& s = overlap[b * n_centre + c];
                            if (s < 0.0) {
                                s = envelope_overlap(atoms[b], atoms[c]);
                            }
                            if (sp.v_max * s < options.skip_bound) {
                                ++patch.shell_pairs_screened;
                                continue;
                            }
                        }
                        tr.shell_pairs.push_back(k);
                    }
                    if (tr.shell_pairs.empty()) {
                        ++patch.unselected_triples;
                        continue;
                    }
                    patch.shell_pairs_evaluated += tr.shell_pairs.size();
                    triples.push_back(std::move(tr));
                }
            }
        }
        patch.triples = triples.size();

        const usize threads = std::max<usize>(1, options.threads ? options.threads : effective_hardware_threads());
        const SingleThreadedBlasScope single_threaded_blas;
        const auto                    directions = direction_table(options.theta_points);
        const auto                    norm       = norm_table();
        patch.device = !options.devices.empty();
        // One output per triple, filled in any order, emitted in triple order.
        vec<vec<std::pair<u64, f64>>> outputs(triples.size());
        vec<usize>                    points(triples.size(), 0);
        const auto evaluate_triple = [&](usize t, const auto& evaluate) {
            const Triple&                tr = triples[t];
            const Atom &A = atoms[tr.a], &B = atoms[tr.b], &C = atoms[tr.c];
            vec<std::pair<usize, usize>> a_pairs;
            const tc::TripleSpec spec = make_spec(A, B, C, *potentials[tr.a], tr.shell_pairs, options, directions, norm, a_pairs);
            const usize          nb = B.orbitals.size(), nc = C.orbitals.size();
            vec<f64>             result(spec.n_a() * nb * nc, 0.0);
            points[t] = evaluate(spec, result.data());
            // Emit: (mu nu | lambda sigma), mu <= nu on A, lambda on B, sigma on C.
            auto& out = outputs[t];
            out.reserve(result.size());
            for (usize q = 0; q < a_pairs.size(); ++q) {
                const auto [i, j] = a_pairs[q];
                const i32 gp = pair_index_lut[static_cast<usize>(A.orbitals[i].index) * n_basis + static_cast<usize>(A.orbitals[j].index)];
                for (usize u = 0; u < nb; ++u) {
                    for (usize v = 0; v < nc; ++v) {
                        const i32 gq = pair_index_lut[static_cast<usize>(B.orbitals[u].index) * n_basis + static_cast<usize>(C.orbitals[v].index)];
                        const u64 lo = static_cast<u64>(std::min(gp, gq)), hi = static_cast<u64>(std::max(gp, gq));
                        out.emplace_back(lo * (2 * n_pairs - lo + 1) / 2 + (hi - lo), result[q * nb * nc + u * nc + v]);
                    }
                }
            }
        };
        if (!triples.empty() && options.devices.empty()) {
            // The public engine ships the GPU evaluator only (no CPU fallback).
            throw std::runtime_error("the exact (AA|BC) pass needs a GPU evaluator, and none could be created "
                                     "(no CUDA device, or out of device memory); run with --three-centre off "
                                     "to keep the contraction's values for these entries");
        }
        {
            // One host thread per device evaluator (each its own stream): one triple's host setup and
            // small kernels overlap the others'. A triple's value does not depend on which one ran it.
            std::atomic<usize> next{0};
            parallel_for(options.devices.size(), options.devices.size(), [&](usize w) {
                ThreeCentreDevice& device = *options.devices[w];
                for (usize t = next++; t < triples.size(); t = next++) {
                    evaluate_triple(t, [&](const tc::TripleSpec& spec, f64* r) { return device.evaluate(spec, r); });
                }
            });
        }
        usize entries = 0;
        for (usize t = 0; t < triples.size(); ++t) {
            patch.grid_points += points[t];
            entries += outputs[t].size();
        }
        // Gather in slot order, in parallel when large: bucket the entries by slot range (a
        // monotone map), then sort each bucket. Slots are unique, so this is the sorted order
        // whatever the buckets.
        struct Entry {
            u64 slot;
            f64 value;
        };
        const usize workers   = entries >= kParallelGather ? threads : 1;
        const usize n_triples = triples.size();
        const usize n_buckets = workers == 1 ? 1 : 8 * workers;
        const f64   per_slot  = static_cast<f64>(n_buckets) / (static_cast<f64>(n_pairs) * static_cast<f64>(n_pairs + 1) / 2.0);
        const auto  bucket_of = [&](u64 slot) { return std::min(n_buckets - 1, static_cast<usize>(static_cast<f64>(slot) * per_slot)); };
        vec<usize>  next(n_triples * n_buckets, 0); // per triple and bucket: counts, then where its next entry goes
        parallel_for(n_triples, workers, [&](usize t) {
            for (const auto& e : outputs[t]) {
                ++next[t * n_buckets + bucket_of(e.first)];
            }
        });
        vec<usize> bucket_first(n_buckets + 1, 0);
        usize      total = 0;
        for (usize b = 0; b < n_buckets; ++b) {
            bucket_first[b] = total;
            for (usize t = 0; t < n_triples; ++t) {
                const usize count       = next[t * n_buckets + b];
                next[t * n_buckets + b] = total;
                total += count;
            }
        }
        bucket_first[n_buckets] = total;
        const std::unique_ptr<Entry[]> all{new Entry[total]}; // left uninitialized: every entry is written below
        parallel_for(n_triples, workers, [&](usize t) {
            usize* at = &next[t * n_buckets];
            for (const auto& [slot, value] : outputs[t]) {
                all[at[bucket_of(slot)]++] = Entry{slot, value};
            }
            vec<std::pair<u64, f64>>().swap(outputs[t]);
        });
        patch.slots.resize(total);
        patch.values.resize(total);
        parallel_for(n_buckets, workers, [&](usize b) {
            std::sort(all.get() + bucket_first[b], all.get() + bucket_first[b + 1],
                      [](const Entry& x, const Entry& y) { return x.slot < y.slot; });
            for (usize i = bucket_first[b]; i < bucket_first[b + 1]; ++i) {
                patch.slots[i]  = all[i].slot;
                patch.values[i] = all[i].value;
            }
        });
        patch.evaluate_ms = std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - start).count();
        return patch;
    }

} // namespace fourier_sto

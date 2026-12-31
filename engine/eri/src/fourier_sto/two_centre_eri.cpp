#include "fourier_sto/two_centre_eri.hpp"

#include "fourier_sto/filon.hpp"
#include "fourier_sto/one_centre_eri.hpp"
#include "fourier_sto/threads.hpp"
#include "sto_math.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <condition_variable>
#include <exception>
#include <functional>
#include <map>
#include <mutex>
#include <numbers>
#include <stdexcept>
#include <thread>
#include <utility>


namespace fourier_sto {
    namespace {

#include "two_centre_tables.inc"

        constexpr f64 kSqrt2 = std::numbers::sqrt2;
        constexpr int kLmaxPair = 2 * kTwoCentreLmax; // multipoles of a one-centre density, |M| of a product

        // ---------------------------------------------------------------- small math

        using namespace sto_math;

        /** The pipeline's real harmonic at a unit vector. */
        f64 real_ylm(int l, int m, f64 x, f64 y, f64 z) {
            const int am = std::abs(m);
            const f64 s  = std::sqrt(x * x + y * y);
            const f64 v  = ylm_norm(l, am) * assoc_legendre(l, am, std::clamp(z, -1.0, 1.0), s);
            if (m == 0) {
                return v;
            }
            const f64 phi = std::atan2(y, x);
            return kSqrt2 * v * (m > 0 ? std::cos(am * phi) : std::sin(am * phi));
        }

        /** One azimuthal component c T_M of a product, T_0 = 1, T_M = sqrt2 cos, T_-M = sqrt2 sin. */
        struct TComp {
            int M = 0;
            f64 c = 0.0;
        };

        /** T_ma T_mb as a sum of at most two T_M. */
        int t_product(int ma, int mb, std::array<TComp, 2>& out) {
            const int  a = std::abs(ma), b = std::abs(mb);
            const bool sin_a = ma < 0, sin_b = mb < 0;
            const f64  scale = (a ? kSqrt2 : 1.0) * (b ? kSqrt2 : 1.0);
            // trig(a phi) trig(b phi) = 1/2 [X1((a-b) phi) +- X2((a+b) phi)]
            struct Term {
                bool sine;
                int  k;
                f64  c;
            };
            std::array<Term, 2> terms{};
            if (!sin_a && !sin_b) {
                terms = {Term{false, a - b, 0.5}, Term{false, a + b, 0.5}};
            } else if (sin_a && sin_b) {
                terms = {Term{false, a - b, 0.5}, Term{false, a + b, -0.5}};
            } else if (!sin_a && sin_b) {
                terms = {Term{true, a + b, 0.5}, Term{true, a - b, -0.5}};
            } else {
                terms = {Term{true, a + b, 0.5}, Term{true, a - b, 0.5}};
            }
            int count = 0;
            for (const Term& term : terms) {
                int k = term.k;
                f64 c = term.c * scale;
                if (term.sine) {
                    if (k == 0) {
                        continue;
                    }
                    if (k < 0) {
                        k = -k;
                        c = -c;
                    }
                    c /= kSqrt2;
                    k = -k; // sin(K phi) = T_-K / sqrt2
                } else {
                    k = std::abs(k);
                    if (k > 0) {
                        c /= kSqrt2;
                    }
                }
                bool merged = false;
                for (int i = 0; i < count; ++i) {
                    if (out[i].M == k) {
                        out[i].c += c;
                        merged = true;
                    }
                }
                if (!merged) {
                    out[count++] = TComp{k, c};
                }
            }
            return count;
        }

        // ---------------------------------------------------------------- tight cores

        // With zeta R above this a function counts as a tight core. Its (AB| densities take the potential route,
        // since the Neumann sum would need L ~ sqrt(zeta R), and that route gets its own rule in xi and eta, graded
        // towards the nuclei: the fixed xi nodes are spaced by ever larger ratios towards xi = 1.
        constexpr f64   kTightZetaR      = 200.0;
        constexpr usize kGradedPoints    = 20;  // Gauss-Legendre nodes per graded panel
        constexpr f64   kGradedRatio     = 3.0; // each panel ends this many times farther from the nucleus
        constexpr int   kTaylorMax       = 24;  // highest power of r in the expansion about the tight centre
        constexpr usize kTaylorCircle    = 64;  // points on the circle |r| = R/4 that gives its coefficients
        constexpr f64   kTaylorNegligible = 1e-18;
        // The potential route goes tile by tile, a few xi nodes times a few eta nodes (a graded panel each way), so
        // that a compact density takes part only in the tiles it reaches.
        constexpr usize kTileXi          = kGradedPoints;
        constexpr usize kTileEta         = kGradedPoints;
        constexpr f64   kTileNegligible  = 1e-18; // a row or column that adds less than this to every integral is left out
        constexpr usize kRowBlock        = 64;  // rows per GEMM; fixed, so the result does not depend on the threads

        /** Gauss-Legendre nodes and weights on the panels between consecutive edges. */
        void panel_rule(vec<f64> edges, vec<f64>& nodes, vec<f64>& weights) {
            std::ranges::sort(edges);
            vec<f64> g(kGradedPoints), w(kGradedPoints);
            gauss_legendre(kGradedPoints, g, w);
            for (usize e = 0; e + 1 < edges.size(); ++e) {
                const f64 half = (edges[e + 1] - edges[e]) / 2;
                for (usize i = 0; i < kGradedPoints; ++i) {
                    nodes.push_back((edges[e] + edges[e + 1]) / 2 + half * g[i]);
                    weights.push_back(half * w[i]);
                }
            }
        }

        /**
         * Threads kept for the whole pass. One pair of heavy atoms runs tens of thousands of short loops, and starting
         * threads for each of them cost more than the loops did. The calling thread is one of the `size`.
         */
        class Team {
          public:
            explicit Team(usize size) {
                for (usize t = 1; t < size; ++t) {
                    workers_.emplace_back([this] { serve(); });
                }
            }
            ~Team() {
                {
                    const std::lock_guard lock{mutex_};
                    stop_ = true;
                }
                announce();
                for (auto& worker : workers_) {
                    worker.join();
                }
            }
            Team(const Team&)            = delete;
            Team& operator=(const Team&) = delete;

            /** work(i) for every i < count, in any order; no two items may write the same value. Not to be nested. */
            template <typename Work>
            void parallel_for(usize count, const Work& work) {
                if (workers_.empty() || count < 2) {
                    for (usize i = 0; i < count; ++i) {
                        work(i);
                    }
                    return;
                }
                std::atomic<usize> next{0};
                const auto         loop = [&] {
                    try {
                        for (usize i = next++; i < count; i = next++) {
                            work(i);
                        }
                    } catch (...) {
                        next = count;
                        const std::lock_guard lock{mutex_};
                        error_ = std::current_exception();
                    }
                };
                {
                    const std::lock_guard lock{mutex_};
                    loop_ = std::cref(loop);
                    open_ = std::min(count - 1, workers_.size());
                }
                announce();
                loop();
                // A worker that has not started by now is not waited for.
                std::unique_lock lock{mutex_};
                open_ = 0;
                idle_.wait(lock, [&] { return active_ == 0; });
                if (error_) {
                    std::rethrow_exception(std::exchange(error_, nullptr));
                }
            }

          private:
            void announce() {
                ++round_;
                round_.notify_all();
            }

            void serve() {
                for (u64 seen = 0;;) {
                    // The next loop usually follows within microseconds: look for it a while before sleeping.
                    for (int k = 0; k < kSpins && round_ == seen; ++k) {
                        std::this_thread::yield();
                    }
                    round_.wait(seen);
                    seen = round_;
                    std::unique_lock lock{mutex_};
                    if (stop_) {
                        return;
                    }
                    if (open_ == 0) {
                        continue;
                    }
                    --open_;
                    ++active_;
                    const auto loop = loop_;
                    lock.unlock();
                    loop();
                    lock.lock();
                    if (--active_ == 0) {
                        idle_.notify_one();
                    }
                }
            }

            static constexpr int kSpins = 64;

            vec<std::thread>        workers_;
            std::mutex              mutex_;
            std::condition_variable idle_;
            std::function<void()>   loop_;       // the current loop
            usize                   open_   = 0; // workers that may still join it
            usize                   active_ = 0; // workers in it
            bool                    stop_   = false;
            std::exception_ptr      error_;
            std::atomic<u64>        round_{0};
        };

        // ---------------------------------------------------------------- one atom pair

        struct Orbital {
            i32 index;
            int n, l, m;
            f64 zeta;
        };

        struct Shell {
            int centre; // 0 = A, 1 = B
            int n, l;
            f64 zeta;
            int first_local; // local functions first_local .. first_local + 2l, m' = -l..l
        };

        /** The entries of one atom pair, slots ascending. */
        struct Output {
            vec<u64> slots;
            vec<f64> values;
            struct Run {
                u64   row; // of the packed upper triangle, ascending
                usize begin;
            };
            vec<Run> rows;
        };

        class PairEvaluator {
          public:
            PairEvaluator(const std::array<const f64*, 2>& centres, const std::array<vec<Orbital>, 2>& orbitals,
                          const TwoCentreOptions& options, Team& team)
                : options_(options), orbitals_(orbitals), team_(team) {
                for (int k = 0; k < 3; ++k) {
                    a_[k] = centres[0][k];
                    d_[k] = centres[1][k] - centres[0][k];
                }
                r_ = std::sqrt(d_[0] * d_[0] + d_[1] * d_[1] + d_[2] * d_[2]);
            }

            void run(std::span<const i32> lut, usize n_pairs, Output& out) {
                build_frame();
                build_shells();
                build_grid();
                build_function_tables();
                eloc_.assign(n_lp_ * n_lp_, 0.0);
                expand_tight_densities();
                list_pairs();
                for (usize i = 0; i + 1 < tiles_.size(); ++i) {
                    potential_route(tiles_[i], tiles_[i + 1]);
                }
                symmetrize();
                neumann_route();
                rotate_and_emit(lut, n_pairs, out);
            }

          private:
            const TwoCentreOptions&       options_;
            const std::array<vec<Orbital>, 2>& orbitals_;
            Team&                         team_;
            f64                           a_[3]{}, d_[3]{}, r_ = 0.0;
            std::array<std::array<f64, 3>, 3> frame_{}; // ex, ey, ez (molecular coordinates)
            std::array<vec<f64>, kTwoCentreLmax + 1> rot_; // [l]: (2l+1)^2, [m+l][m'+l], molecular m, local m'

            vec<Shell> shells_;
            usize      n_local_ = 0, n_lp_ = 0;
            vec<int>   local_shell_, local_m_; // per local function

            // grid
            vec<f64>   xo_, wo_;  // kept outer x nodes and weights
            vec<int>   ko_;       // their index in the generated table
            vec<f64>   xp_, wp_;  // panel nodes (n_outer * panel_points), weights
            vec<f64>   eta_, weta_;   // Neumann projections
            vec<f64>   xv_, wv_, etav_, wetav_; // potential route
            vec<usize> tiles_; // first V-point of each tile, and the end
            vec<f64>   wtv_;   // weight times Jacobian per V-point
            struct Column {    // an azimuthal component of a local pair's density
                usize pair;
                f64   c;
                usize f, g;
            };
            std::map<int, vec<Column>>   columns_; // by M
            vec<std::pair<usize, usize>> one_centre_;
            vec<f64>                     dc_, kept_dc_; // potential_route's column densities, kept allocated
            usize      n_outer_ = 0, n_eta_ = 0;

            // geometry and function tables; V-points = xv_ x etav_, tile by tile; X-points = (outer + panel) x eta
            struct Geom {
                vec<f64> ra, rb, ca, sa, cb, sb, jac;
            };
            Geom     gv_, gx_;
            vec<f64> fv_, fx_; // [local][point]

            // An (AB| density around its tight core is a sum of one-centre terms r^power e^(-zeta r) Y_LM.
            struct TightTerm {
                int L, M, power;
                f64 c;
            };
            struct TightDensity {
                usize          pair;
                int            shell; // of the tight function
                vec<TightTerm> terms;
            };
            vec<TightDensity> tight_;
            vec<bool>         is_tight_; // [local pair]

            vec<f64> eloc_; // [local pair][local pair]

            [[nodiscard]] usize lp(usize f, usize g) const {
                if (f > g) {
                    std::swap(f, g);
                }
                return g * (g + 1) / 2 + f;
            }

            void build_frame() {
                std::array<f64, 3> ez{d_[0] / r_, d_[1] / r_, d_[2] / r_};
                std::array<f64, 3> t = std::abs(ez[0]) < 0.9 ? std::array<f64, 3>{1, 0, 0} : std::array<f64, 3>{0, 1, 0};
                const f64          dot = t[0] * ez[0] + t[1] * ez[1] + t[2] * ez[2];
                std::array<f64, 3> ex{t[0] - dot * ez[0], t[1] - dot * ez[1], t[2] - dot * ez[2]};
                const f64          nx = std::sqrt(ex[0] * ex[0] + ex[1] * ex[1] + ex[2] * ex[2]);
                for (auto& v : ex) {
                    v /= nx;
                }
                const std::array<f64, 3> ey{ez[1] * ex[2] - ez[2] * ex[1], ez[2] * ex[0] - ez[0] * ex[2],
                                            ez[0] * ex[1] - ez[1] * ex[0]};
                frame_ = {ex, ey, ez};
                // Rreal^(l)[m][m'] = int Y_lm(molecular direction of u) Y_lm'(u) dOmega_u (exact: degree <= 6)
                constexpr usize nu = 8, nphi = 16;
                vec<f64>        u(nu), wu(nu);
                gauss_legendre(nu, u, wu);
                for (int l = 0; l <= kTwoCentreLmax; ++l) {
                    const int w = 2 * l + 1;
                    rot_[l].assign(static_cast<usize>(w * w), 0.0);
                    for (usize i = 0; i < nu; ++i) {
                        const f64 st = std::sqrt(1.0 - u[i] * u[i]);
                        for (usize j = 0; j < nphi; ++j) {
                            const f64 ph = 2.0 * kPi * static_cast<f64>(j) / nphi;
                            const f64 lx = st * std::cos(ph), ly = st * std::sin(ph), lz = u[i];
                            f64       mol[3];
                            for (int k = 0; k < 3; ++k) {
                                mol[k] = lx * ex[k] + ly * ey[k] + lz * ez[k];
                            }
                            const f64 wt = wu[i] * 2.0 * kPi / nphi;
                            for (int mm = -l; mm <= l; ++mm) {
                                const f64 ym = real_ylm(l, mm, mol[0], mol[1], mol[2]);
                                for (int ml = -l; ml <= l; ++ml) {
                                    rot_[l][static_cast<usize>((mm + l) * w + ml + l)] +=
                                        wt * ym * real_ylm(l, ml, lx, ly, lz);
                                }
                            }
                        }
                    }
                }
            }

            void build_shells() {
                for (int c = 0; c < 2; ++c) {
                    for (const Orbital& o : orbitals_[c]) {
                        const bool known = std::ranges::any_of(shells_, [&](const Shell& s) {
                            return s.centre == c && s.n == o.n && s.l == o.l && s.zeta == o.zeta;
                        });
                        if (!known) {
                            shells_.push_back(Shell{c, o.n, o.l, o.zeta, static_cast<int>(n_local_)});
                            for (int mm = -o.l; mm <= o.l; ++mm) {
                                local_shell_.push_back(static_cast<int>(shells_.size() - 1));
                                local_m_.push_back(mm);
                            }
                            n_local_ += static_cast<usize>(2 * o.l + 1);
                        }
                    }
                }
                n_lp_ = n_local_ * (n_local_ + 1) / 2;
            }

            void build_grid() {
                f64 zeta_min = 1e300;
                for (const Shell& s : shells_) {
                    zeta_min = std::min(zeta_min, s.zeta);
                }
                // Every density decays at least like e^(-zeta_min R x): stop at e^-60.
                const f64 x_cap = std::min(2000.0, 60.0 / (zeta_min * r_));
                const usize np  = options_.panel_points;
                vec<f64>    g(np), wg(np);
                gauss_legendre(np, g, wg);
                f64 lower = 0.0;
                for (int k = 0; k < kXiNodes && kXiX[k] <= x_cap; ++k) {
                    xo_.push_back(kXiX[k]);
                    wo_.push_back(kXiW[k]);
                    ko_.push_back(k);
                    const f64 half = (kXiX[k] - lower) / 2;
                    for (usize s = 0; s < np; ++s) {
                        xp_.push_back(lower + half * (g[s] + 1.0));
                        wp_.push_back(half * wg[s]);
                    }
                    lower = kXiX[k];
                }
                n_outer_ = xo_.size();
                n_eta_   = options_.eta_points;
                eta_.resize(n_eta_);
                weta_.resize(n_eta_);
                gauss_legendre(n_eta_, eta_, weta_);
                std::array<f64, 2> zeta_r{0.0, 0.0};
                for (const Shell& s : shells_) {
                    zeta_r[s.centre] = std::max(zeta_r[s.centre], s.zeta * r_);
                }
                if (std::max(zeta_r[0], zeta_r[1]) < kTightZetaR) {
                    xv_    = xo_;
                    wv_    = wo_;
                    etav_  = eta_;
                    wetav_ = weta_;
                    return;
                }
                vec<f64> eta_edges{-1.0, 0.0, 1.0}, x_edges{0.0, x_cap};
                for (int c = 0; c < 2; ++c) {
                    for (f64 d = 1.0 / kGradedRatio; d * zeta_r[c] > 2.0; d /= kGradedRatio) {
                        eta_edges.push_back(c == 0 ? d - 1.0 : 1.0 - d);
                    }
                }
                for (f64 d = 2.0 / std::max(zeta_r[0], zeta_r[1]); d < x_cap / 1.5; d *= kGradedRatio) {
                    x_edges.push_back(d);
                }
                panel_rule(std::move(eta_edges), etav_, wetav_);
                panel_rule(std::move(x_edges), xv_, wv_);
            }

            void fill_geometry(const vec<f64>& xs, const vec<f64>& etas, Geom& g) const {
                const usize n_eta = etas.size();
                const usize n     = xs.size() * n_eta;
                for (auto* v : {&g.ra, &g.rb, &g.ca, &g.sa, &g.cb, &g.sb, &g.jac}) {
                    v->resize(n);
                }
                const f64 h = r_ / 2;
                for (usize i = 0; i < xs.size(); ++i) {
                    const f64 x = xs[i];
                    for (usize j = 0; j < n_eta; ++j) {
                        const f64   eta = etas[j], ope = 1.0 + eta, ome = 1.0 - eta;
                        const usize p   = i * n_eta + j;
                        const f64   s   = std::sqrt(x * (2.0 + x) * ope * ome);
                        g.ra[p]         = h * (x + ope);
                        g.rb[p]         = h * (x + ome);
                        g.ca[p]         = (ope + x * eta) / (x + ope);
                        g.sa[p]         = s / (x + ope);
                        g.cb[p]         = (x * eta - ome) / (x + ome);
                        g.sb[p]         = s / (x + ome);
                        g.jac[p]        = h * h * h * (x * (2.0 + x) + ope * ome);
                    }
                }
            }

            void fill_tiles() {
                const usize n_eta = etav_.size(), n = xv_.size() * n_eta;
                Geom        whole;
                fill_geometry(xv_, etav_, whole);
                vec<usize> order;
                order.reserve(n);
                tiles_ = {0};
                for (usize i0 = 0; i0 < xv_.size(); i0 += kTileXi) {
                    for (usize j0 = 0; j0 < n_eta; j0 += kTileEta) {
                        for (usize i = i0; i < std::min(i0 + kTileXi, xv_.size()); ++i) {
                            for (usize j = j0; j < std::min(j0 + kTileEta, n_eta); ++j) {
                                order.push_back(i * n_eta + j);
                            }
                        }
                        tiles_.push_back(order.size());
                    }
                }
                for (auto field : {&Geom::ra, &Geom::rb, &Geom::ca, &Geom::sa, &Geom::cb, &Geom::sb, &Geom::jac}) {
                    (gv_.*field).resize(n);
                    for (usize p = 0; p < n; ++p) {
                        (gv_.*field)[p] = (whole.*field)[order[p]];
                    }
                }
                wtv_.resize(n);
                for (usize p = 0; p < n; ++p) {
                    wtv_[p] = wv_[order[p] / n_eta] * wetav_[order[p] % n_eta] * gv_.jac[p];
                }
            }

            void tabulate(const Geom& g, vec<f64>& table) const {
                const usize n = g.ra.size();
                table.assign(n_local_ * n, 0.0);
                for (usize f = 0; f < n_local_; ++f) {
                    const Shell& s  = shells_[static_cast<usize>(local_shell_[f])];
                    const int    am = std::abs(local_m_[f]);
                    const f64    nr = sto_norm(s.n, s.zeta) * ylm_norm(s.l, am);
                    const auto&  r  = s.centre == 0 ? g.ra : g.rb;
                    const auto&  c  = s.centre == 0 ? g.ca : g.cb;
                    const auto&  sn = s.centre == 0 ? g.sa : g.sb;
                    for (usize p = 0; p < n; ++p) {
                        table[f * n + p] = nr * ipow(r[p], s.n - 1) * std::exp(-s.zeta * r[p])
                                           * assoc_legendre(s.l, am, c[p], sn[p]);
                    }
                }
            }

            void build_function_tables() {
                fill_tiles();
                vec<f64> xall = xo_;
                xall.insert(xall.end(), xp_.begin(), xp_.end());
                fill_geometry(xall, eta_, gx_);
                tabulate(gv_, fv_);
                tabulate(gx_, fx_);
            }

            // ------------------------------------------------ (AB| densities around a tight core

            /** The tight function of an (AB| pair, or -1: the one with the larger exponent, if that is tight. */
            [[nodiscard]] int tight_function(usize f, usize g) const {
                const f64   zf = shells_[static_cast<usize>(local_shell_[f])].zeta;
                const f64   zg = shells_[static_cast<usize>(local_shell_[g])].zeta;
                const usize t  = zf >= zg ? f : g;
                return std::max(zf, zg) * r_ >= kTightZetaR ? static_cast<int>(t) : -1;
            }

            /**
             * Taylor coefficients in r / r0 of a function on the other centre, along the direction with cosine c
             * from the tight one, without its azimuthal factor. The function is analytic for |r| < R, so Cauchy's
             * formula on the circle |r| = r0 gives them without cancellation.
             */
            void taylor(const Shell& s, int am, f64 c, f64 r0, std::array<f64, kTaylorMax + 1>& a) const {
                using cplx        = std::complex<f64>;
                const f64 norm    = sto_norm(s.n, s.zeta) * ylm_norm(s.l, am);
                const f64 other_z = s.centre == 0 ? -r_ : r_;
                const f64 sine    = std::sqrt((1.0 - c) * (1.0 + c));
                a.fill(0.0);
                for (usize j = 0; j < kTaylorCircle; ++j) {
                    const f64  phase = 2.0 * kPi * static_cast<f64>(j) / static_cast<f64>(kTaylorCircle);
                    const cplx r     = std::polar(r0, phase);
                    const cplx z     = r * c - other_z;
                    const cplx rho2  = r * r - 2.0 * other_z * c * r + r_ * r_;
                    const cplx rho   = std::sqrt(rho2);
                    // rho^l P_l^m as a polynomial in z, r sin(theta) and rho^2
                    cplx solid = 1.0, below = 0.0;
                    for (int i = 1; i <= am; ++i) {
                        solid *= (2.0 * i - 1.0) * r * sine;
                    }
                    for (int k = am + 1; k <= s.l; ++k) {
                        const cplx next = ((2.0 * k - 1.0) * z * solid - (k + am - 1.0) * rho2 * below) / static_cast<f64>(k - am);
                        below           = solid;
                        solid           = next;
                    }
                    cplx value = norm * solid * std::exp(-s.zeta * rho);
                    for (int i = 0; i < s.n - 1 - s.l; ++i) {
                        value *= rho;
                    }
                    for (int k = 0; k <= kTaylorMax; ++k) {
                        a[static_cast<usize>(k)] += (value * std::polar(1.0, -phase * k)).real() / static_cast<f64>(kTaylorCircle);
                    }
                }
            }

            void expand_tight_densities() {
                is_tight_.assign(n_lp_, false);
                constexpr usize nu = kTaylorMax + kTwoCentreLmax + 2; // exact: every integrand is a polynomial in u
                vec<f64>        u(nu), wu(nu);
                gauss_legendre(nu, u, wu);
                const f64 r0 = r_ / 4;
                for (usize g = 0; g < n_local_; ++g) {
                    for (usize f = 0; f < g; ++f) {
                        if (shells_[static_cast<usize>(local_shell_[f])].centre == shells_[static_cast<usize>(local_shell_[g])].centre) {
                            continue;
                        }
                        const int t = tight_function(f, g);
                        if (t < 0) {
                            continue;
                        }
                        const usize  tight = static_cast<usize>(t), other = tight == f ? g : f;
                        const Shell& st     = shells_[static_cast<usize>(local_shell_[tight])];
                        const int    am_t = std::abs(local_m_[tight]), am_o = std::abs(local_m_[other]);
                        vec<std::array<f64, kTaylorMax + 1>> a(nu);
                        for (usize j = 0; j < nu; ++j) {
                            taylor(shells_[static_cast<usize>(local_shell_[other])], am_o, u[j], r0, a[j]);
                        }
                        // The charge of term k relative to a constant is a_k (n + k + 1)! / (n + 1)! / (zeta r0)^k.
                        f64 largest = 0.0;
                        std::array<f64, kTaylorMax + 1> size{};
                        for (int k = 0; k <= kTaylorMax; ++k) {
                            for (usize j = 0; j < nu; ++j) {
                                size[static_cast<usize>(k)] = std::max(size[static_cast<usize>(k)], std::abs(a[j][static_cast<usize>(k)]));
                            }
                            size[static_cast<usize>(k)] *= std::exp(log_factorial(st.n + k + 1) - log_factorial(st.n + 1)
                                                                    - k * std::log(st.zeta * r0));
                            largest = std::max(largest, size[static_cast<usize>(k)]);
                        }
                        TightDensity         density{lp(f, g), local_shell_[tight], {}};
                        std::array<TComp, 2> comps{};
                        const int            nc = t_product(local_m_[f], local_m_[g], comps);
                        for (int k = 0; k <= kTaylorMax; ++k) {
                            if (size[static_cast<usize>(k)] <= kTaylorNegligible * largest) {
                                continue;
                            }
                            for (int i = 0; i < nc; ++i) {
                                const int am = std::abs(comps[i].M);
                                for (int big_l = am; big_l <= st.l + k; ++big_l) {
                                    f64 q = 0.0;
                                    for (usize j = 0; j < nu; ++j) {
                                        const f64 sine = std::sqrt((1.0 - u[j]) * (1.0 + u[j]));
                                        q += wu[j] * a[j][static_cast<usize>(k)] * assoc_legendre(st.l, am_t, u[j], sine)
                                             * assoc_legendre(big_l, am, u[j], sine);
                                    }
                                    if ((st.l + big_l + k) % 2 != 0) {
                                        continue; // zero by parity
                                    }
                                    density.terms.push_back(TightTerm{
                                        big_l, comps[i].M, st.n - 1 + k,
                                        q * 2.0 * kPi * comps[i].c * sto_norm(st.n, st.zeta) * ylm_norm(st.l, am_t)
                                            * ylm_norm(big_l, am) / ipow(r0, k)});
                                }
                            }
                        }
                        is_tight_[density.pair] = true;
                        tight_.push_back(std::move(density));
                    }
                }
            }

            // ------------------------------------------------ (AA|BB), (AA|AB), (AB|BB), tight (AB|AB)

            /** What every tile of the potential route needs: the column densities by M, and the one-centre local pairs. */
            void list_pairs() {
                for (usize g = 0; g < n_local_; ++g) {
                    for (usize f = 0; f <= g; ++f) {
                        const int cf = shells_[static_cast<usize>(local_shell_[f])].centre;
                        const int cg = shells_[static_cast<usize>(local_shell_[g])].centre;
                        if (cf == cg) {
                            one_centre_.emplace_back(f, g);
                        }
                        if (cf == 0 && cg == 0) {
                            continue; // (AA|AA) is one-centre; (BB|AA) comes from the A rows
                        }
                        std::array<TComp, 2> comps{};
                        const int            nc = t_product(local_m_[f], local_m_[g], comps);
                        for (int i = 0; i < nc; ++i) {
                            columns_[comps[i].M].push_back(Column{lp(f, g), comps[i].c, f, g});
                        }
                    }
                }
            }

            /** The part of these integrals from the points [offset, end), a tile; each into one triangle of eloc_. */
            void potential_route(usize offset, usize end) {
                const usize npv = end - offset, n_all = wtv_.size();
                const f64*  wt  = &wtv_[offset];
                // Angular factors N_LM P_L^|M| about each centre, L <= 6.
                std::array<vec<f64>, 2> ang;
                for (int c = 0; c < 2; ++c) {
                    ang[c].assign(static_cast<usize>((kLmaxPair + 1) * (kLmaxPair + 1)) * npv, 0.0);
                    const f64* cs = (c == 0 ? gv_.ca : gv_.cb).data() + offset;
                    const f64* sn = (c == 0 ? gv_.sa : gv_.sb).data() + offset;
                    for (int big_l = 0; big_l <= kLmaxPair; ++big_l) {
                        for (int am = 0; am <= big_l; ++am) {
                            const f64 nn  = ylm_norm(big_l, am);
                            f64*      row = &ang[c][static_cast<usize>(big_l * (kLmaxPair + 1) + am) * npv];
                            for (usize p = 0; p < npv; ++p) {
                                row[p] = nn * assoc_legendre(big_l, am, cs[p], sn[p]);
                            }
                        }
                    }
                }
                // Radial potentials per one-centre shell pair and L (weights folded in).
                std::map<std::tuple<int, int, int>, vec<f64>> radial; // (shell1 <= shell2, L)
                // The same with the angular factor, per term of a tight density (shell, L, |M|, power).
                std::map<std::tuple<int, int, int, int>, vec<f64>> tight_potential;
                for (int s2 = 0; s2 < static_cast<int>(shells_.size()); ++s2) {
                    for (int s1 = 0; s1 <= s2; ++s1) {
                        const Shell& a = shells_[static_cast<usize>(s1)];
                        const Shell& b = shells_[static_cast<usize>(s2)];
                        for (int big_l = 0; a.centre == b.centre && big_l <= a.l + b.l; ++big_l) {
                            radial[{s1, s2, big_l}];
                        }
                    }
                }
                for (const TightDensity& density : tight_) {
                    for (const TightTerm& term : density.terms) {
                        tight_potential[{density.shell, term.L, std::abs(term.M), term.power}];
                    }
                }
                vec<decltype(radial)::value_type*>          radial_items;
                vec<decltype(tight_potential)::value_type*> tight_items;
                for (auto& item : radial) {
                    radial_items.push_back(&item);
                }
                for (auto& item : tight_potential) {
                    tight_items.push_back(&item);
                }
                team_.parallel_for(radial_items.size(), [&](usize i) {
                    const auto [s1, s2, big_l] = radial_items[i]->first;
                    const Shell&          a = shells_[static_cast<usize>(s1)];
                    const Shell&          b = shells_[static_cast<usize>(s2)];
                    const f64*            r = (a.centre == 0 ? gv_.ra : gv_.rb).data() + offset;
                    const f64             pre = 4.0 * kPi / (2.0 * big_l + 1.0) * sto_norm(a.n, a.zeta) * sto_norm(b.n, b.zeta);
                    const PotentialRadial potential{big_l, a.n + b.n - 2, a.zeta + b.zeta};
                    vec<f64>&             v = radial_items[i]->second;
                    v.resize(npv);
                    for (usize p = 0; p < npv; ++p) {
                        v[p] = pre * potential(r[p]) * wt[p];
                    }
                });
                team_.parallel_for(tight_items.size(), [&](usize i) {
                    const auto [shell, big_l, am, power] = tight_items[i]->first;
                    const Shell&          s   = shells_[static_cast<usize>(shell)];
                    const f64*            r   = (s.centre == 0 ? gv_.ra : gv_.rb).data() + offset;
                    const f64*            cs  = (s.centre == 0 ? gv_.ca : gv_.cb).data() + offset;
                    const f64*            sn  = (s.centre == 0 ? gv_.sa : gv_.sb).data() + offset;
                    const f64             pre = 4.0 * kPi / (2.0 * big_l + 1.0) * ylm_norm(big_l, am);
                    const PotentialRadial potential{big_l, power, s.zeta};
                    vec<f64>&             v = tight_items[i]->second;
                    v.resize(npv);
                    for (usize p = 0; p < npv; ++p) {
                        v[p] = pre * potential(r[p]) * assoc_legendre(big_l, am, cs[p], sn[p]) * wt[p];
                    }
                });

                // Rows: one-centre local pairs on A (against BB and AB) and on B (against AB), and tight AB pairs
                // (against AB).
                constexpr int kTightRow = 2;
                struct Row {
                    usize    pair   = 0;
                    int      centre = 0; // 0 = A, 1 = B, or kTightRow
                    vec<f64> v;
                };
                for (int big_m = -kLmaxPair; big_m <= kLmaxPair; ++big_m) {
                    auto col_it = columns_.find(big_m);
                    if (col_it == columns_.end()) {
                        continue;
                    }
                    vec<Row> rows(one_centre_.size() + tight_.size()); // without the ones that have no such M
                    team_.parallel_for(rows.size(), [&](usize i) {
                        vec<f64>&  v   = rows[i].v;
                        const auto add = [&](f64 c, const vec<f64>& potential, const f64* angular) {
                            v.resize(npv, 0.0);
                            for (usize p = 0; p < npv; ++p) {
                                v[p] += c * potential[p] * (angular ? angular[p] : 1.0);
                            }
                        };
                        if (i >= one_centre_.size()) {
                            const TightDensity& density = tight_[i - one_centre_.size()];
                            rows[i].pair   = density.pair;
                            rows[i].centre = kTightRow;
                            for (const TightTerm& term : density.terms) {
                                if (term.M == big_m) {
                                    add(term.c, tight_potential.at({density.shell, term.L, std::abs(term.M), term.power}), nullptr);
                                }
                            }
                            return;
                        }
                        const auto [f, g] = one_centre_[i];
                        const int    s1 = std::min(local_shell_[f], local_shell_[g]), s2 = std::max(local_shell_[f], local_shell_[g]);
                        const Shell& sf = shells_[static_cast<usize>(local_shell_[f])];
                        const Shell& sg = shells_[static_cast<usize>(local_shell_[g])];
                        rows[i].pair   = lp(f, g);
                        rows[i].centre = sf.centre;
                        for (int big_l = std::abs(big_m); big_l <= sf.l + sg.l; ++big_l) {
                            const f64 gaunt = real_gaunt(sf.l, local_m_[f], sg.l, local_m_[g], big_l, big_m);
                            if (gaunt != 0.0) {
                                add(gaunt, radial.at({s1, s2, big_l}),
                                    &ang[sf.centre][static_cast<usize>(big_l * (kLmaxPair + 1) + std::abs(big_m)) * npv]);
                            }
                        }
                    });
                    std::erase_if(rows, [](const Row& row) { return row.v.empty(); });
                    if (rows.empty()) {
                        continue;
                    }
                    // Leave out what cannot matter: a column adds at most 2 pi sum_p |density| max_rows |potential|.
                    vec<f64> largest(npv);
                    // largest[p] = max |values(i)[p]| over i < count, in strips of points
                    const auto find_largest = [&](usize count, const auto& values) {
                        constexpr usize kStrip = 64;
                        team_.parallel_for((npv + kStrip - 1) / kStrip, [&](usize strip) {
                            const usize first = strip * kStrip, last = std::min(first + kStrip, npv);
                            std::fill(&largest[first], &largest[first] + (last - first), 0.0);
                            for (usize i = 0; i < count; ++i) {
                                const f64* v = values(i);
                                for (usize p = first; p < last; ++p) {
                                    largest[p] = std::max(largest[p], std::abs(v[p]));
                                }
                            }
                        });
                    };
                    find_largest(rows.size(), [&](usize i) { return rows[i].v.data(); });
                    const vec<Column>& all_cols = col_it->second;
                    dc_.resize(std::max(dc_.size(), all_cols.size() * npv));
                    f64* const         dc = dc_.data();
                    vec<char>          keep(all_cols.size());
                    team_.parallel_for(all_cols.size(), [&](usize j) {
                        const f64* gf    = &fv_[all_cols[j].f * n_all + offset];
                        const f64* gg    = &fv_[all_cols[j].g * n_all + offset];
                        f64        bound = 0.0;
                        for (usize p = 0; p < npv; ++p) {
                            dc[j * npv + p] = gf[p] * gg[p] * all_cols[j].c;
                            bound += std::abs(dc[j * npv + p]) * largest[p];
                        }
                        keep[j] = 2.0 * kPi * bound > kTileNegligible;
                    });
                    // AB columns first: the rows on B and the tight ones take only those.
                    struct Kept {
                        usize pair;
                        bool  tight;
                    };
                    vec<Kept>  cols;
                    vec<usize> from; // of all_cols
                    usize      n_ab = 0;
                    for (const bool ab : {true, false}) {
                        for (usize j = 0; j < all_cols.size(); ++j) {
                            const int cf = shells_[static_cast<usize>(local_shell_[all_cols[j].f])].centre;
                            const int cg = shells_[static_cast<usize>(local_shell_[all_cols[j].g])].centre;
                            if (!keep[j] || (cf != cg) != ab) {
                                continue;
                            }
                            cols.push_back(Kept{all_cols[j].pair, is_tight_[all_cols[j].pair]});
                            from.push_back(j);
                        }
                        n_ab = ab ? cols.size() : n_ab;
                    }
                    kept_dc_.resize(std::max(kept_dc_.size(), cols.size() * npv));
                    team_.parallel_for(cols.size(), [&](usize j) { std::copy_n(&dc[from[j] * npv], npv, &kept_dc_[j * npv]); });
                    find_largest(cols.size(), [&](usize j) { return &kept_dc_[j * npv]; });
                    team_.parallel_for(rows.size(), [&](usize i) {
                        f64 bound = 0.0;
                        for (usize p = 0; p < npv; ++p) {
                            bound += std::abs(rows[i].v[p]) * largest[p];
                        }
                        if (2.0 * kPi * bound <= kTileNegligible) {
                            rows[i].v.clear();
                        }
                    });
                    std::erase_if(rows, [](const Row& row) { return row.v.empty(); });
                    // Rows on A (with every column) first, in blocks that hold one kind of row.
                    std::ranges::stable_partition(rows, [](const Row& row) { return row.centre == 0; });
                    const usize n_a = static_cast<usize>(std::ranges::count(rows, 0, &Row::centre));
                    vec<std::pair<usize, usize>> blocks;
                    for (const auto& [begin, stop] : {std::pair{usize{0}, n_a}, std::pair{n_a, rows.size()}}) {
                        for (usize i = begin; i < stop; i += kRowBlock) {
                            blocks.emplace_back(i, std::min(i + kRowBlock, stop));
                        }
                    }
                    team_.parallel_for(blocks.size(), [&](usize block) {
                        const auto [begin, stop] = blocks[block];
                        const usize n_cols       = begin < n_a ? cols.size() : n_ab;
                        if (n_cols == 0) {
                            return;
                        }
                        // Kept per thread: giving these back to the system each time costs more than the product.
                        thread_local vec<f64> vr, out;
                        vr.resize(std::max(vr.size(), (stop - begin) * npv));
                        out.resize(std::max(out.size(), (stop - begin) * n_cols));
                        for (usize i = begin; i < stop; ++i) {
                            std::ranges::copy(rows[i].v, vr.begin() + static_cast<std::ptrdiff_t>((i - begin) * npv));
                        }
                        gemm_abt(stop - begin, n_cols, npv, 2.0 * kPi, vr.data(), kept_dc_.data(), 0.0, out.data());
                        for (usize i = begin; i < stop; ++i) {
                            const usize a = rows[i].pair;
                            for (usize j = 0; j < n_cols; ++j) {
                                const usize b = cols[j].pair;
                                if (rows[i].centre == kTightRow && cols[j].tight && a > b) {
                                    continue; // both are rows: count the integral once
                                }
                                eloc_[a * n_lp_ + b] += out[(i - begin) * n_cols + j];
                            }
                        }
                    });
                }
            }

            /** The potential route wrote each integral once, at [a][b] or [b][a]. */
            void symmetrize() {
                constexpr usize kBlock = 64;
                team_.parallel_for((n_lp_ + kBlock - 1) / kBlock, [&](usize block) {
                    const usize first = block * kBlock, last = std::min(first + kBlock, n_lp_);
                    for (usize j0 = first; j0 < n_lp_; j0 += kBlock) {
                        for (usize i = first; i < last; ++i) {
                            for (usize j = std::max(j0, i + 1); j < std::min(j0 + kBlock, n_lp_); ++j) {
                                eloc_[i * n_lp_ + j] += eloc_[j * n_lp_ + i];
                                eloc_[j * n_lp_ + i] = eloc_[i * n_lp_ + j];
                            }
                        }
                    }
                });
            }

            // ------------------------------------------------ (AB|AB): Neumann expansion

            void neumann_route() {
                const int   lmax = std::min(options_.l_max, kQLmax);
                const usize nl   = static_cast<usize>(lmax + 1);
                const usize np   = options_.panel_points;
                const usize nxa  = n_outer_ + xp_.size();
                const f64   h3   = 1.0; // (R/2)^3 is in the Jacobian already

                struct Density {
                    usize f, g, pair;
                    std::array<TComp, 2> comps;
                    int                  nc;
                };
                vec<Density> dens;
                for (usize f = 0; f < n_local_; ++f) {
                    if (shells_[static_cast<usize>(local_shell_[f])].centre != 0) {
                        continue;
                    }
                    for (usize g = 0; g < n_local_; ++g) {
                        if (shells_[static_cast<usize>(local_shell_[g])].centre != 1) {
                            continue;
                        }
                        if (is_tight_[lp(f, g)]) {
                            continue; // in the potential route
                        }
                        Density d{f, g, lp(f, g), {}, 0};
                        d.nc = t_product(local_m_[f], local_m_[g], d.comps);
                        dens.push_back(d);
                    }
                }
                vec<f64> pbar(nl * n_eta_);
                vec<f64> pxi(nl * xp_.size());
                                for (int am = 0; am <= kLmaxPair; ++am) {
                    // densities with a component of this |M|, and their phi weights (cos, sin parts)
                    vec<usize>              sel;
                    vec<std::array<f64, 2>> aw;
                    for (usize i = 0; i < dens.size(); ++i) {
                        std::array<f64, 2> w{0.0, 0.0};
                        bool               any = false;
                        for (int k = 0; k < dens[i].nc; ++k) {
                            const TComp& t = dens[i].comps[static_cast<usize>(k)];
                            if (std::abs(t.M) != am) {
                                continue;
                            }
                            any = true;
                            if (am == 0) {
                                w[0] += t.c * 2.0 * kPi;
                            } else if (t.M > 0) {
                                w[0] += t.c * kSqrt2 * kPi;
                            } else {
                                w[1] += t.c * kSqrt2 * kPi;
                            }
                        }
                        if (any) {
                            sel.push_back(i);
                            aw.push_back(w);
                        }
                    }
                    if (sel.empty() || am > lmax) {
                        continue;
                    }
                    // Pbar_L^am(eta_j) and P_L^am(xi) at the panel nodes.
                    std::fill(pbar.begin(), pbar.end(), 0.0);
                    for (int big_l = am; big_l <= lmax; ++big_l) {
                        for (usize j = 0; j < n_eta_; ++j) {
                            pbar[static_cast<usize>(big_l) * n_eta_ + j] =
                                assoc_legendre(big_l, am, eta_[j], std::sqrt((1.0 - eta_[j]) * (1.0 + eta_[j])));
                        }
                    }
                    std::fill(pxi.begin(), pxi.end(), 0.0);
                    for (usize s = 0; s < xp_.size(); ++s) {
                        const f64 x = xp_[s], xi = 1.0 + x, sq = std::sqrt(x * (2.0 + x));
                        f64       pmm = 1.0;
                        for (int i = 1; i <= am; ++i) {
                            pmm *= (2.0 * i - 1.0) * sq;
                        }
                        f64 p0 = pmm, p1 = xi * (2.0 * am + 1.0) * pmm;
                        pxi[static_cast<usize>(am) * xp_.size() + s] = p0;
                        if (am + 1 <= lmax) {
                            pxi[static_cast<usize>(am + 1) * xp_.size() + s] = p1;
                        }
                        for (int big_l = am + 1; big_l < lmax; ++big_l) {
                            const f64 p2 = ((2.0 * big_l + 1.0) * xi * p1 - (big_l + am) * p0) / (big_l - am + 1.0);
                            pxi[static_cast<usize>(big_l + 1) * xp_.size() + s] = p2;
                            p0 = p1;
                            p1 = p2;
                        }
                    }
                    // Projections: fo[L][d][k] (outer nodes) and cu[L][d][k] = int_1^{xi_k} F P_L^am.
                    const usize nd = sel.size();
                    vec<f64>    fo(nl * nd * n_outer_, 0.0), cu(nl * nd * n_outer_, 0.0);
                    team_.parallel_for(nd, [&](usize di) {
                        const Density& d = dens[sel[di]];
                        vec<f64>       h(nxa * n_eta_), b(nxa * nl);
                        for (usize p = 0; p < nxa * n_eta_; ++p) {
                            h[p] = fx_[d.f * nxa * n_eta_ + p] * fx_[d.g * nxa * n_eta_ + p] * gx_.jac[p] * h3
                                   * weta_[p % n_eta_];
                        }
                        gemm_abt(nxa, nl, n_eta_, 1.0, h.data(), pbar.data(), 0.0, b.data()); // b[x][L]
                        for (usize big_l = static_cast<usize>(am); big_l < nl; ++big_l) {
                            f64* fo_row = &fo[(big_l * nd + di) * n_outer_];
                            f64* cu_row = &cu[(big_l * nd + di) * n_outer_];
                            f64  acc    = 0.0;
                            for (usize k = 0; k < n_outer_; ++k) {
                                fo_row[k] = b[k * nl + big_l];
                                for (usize s = 0; s < np; ++s) {
                                    const usize q = k * np + s;
                                    acc += wp_[q] * b[(n_outer_ + q) * nl + big_l] * pxi[big_l * xp_.size() + q];
                                }
                                cu_row[k] = acc;
                            }
                        }
                    });
                    // S[d1][d2] = sum_L K_L int int F1 F2 P(xi<) Q(xi>)
                    vec<f64> s(nd * nd, 0.0); // the xi1 > xi2 half; the other one is its transpose
                    team_.parallel_for((nd + kRowBlock - 1) / kRowBlock, [&](usize block) {
                        const usize first = block * kRowBlock, n_rows = std::min(kRowBlock, nd - first);
                        vec<f64>    x(n_rows * n_outer_);
                        for (int big_l = am; big_l <= lmax; ++big_l) {
                            const usize L = static_cast<usize>(big_l);
                            const f64   kl = (2.0 / r_) * (2.0 * big_l + 1.0) * (am == 0 ? 1.0 : 2.0) * (am % 2 ? -1.0 : 1.0)
                                           * std::exp(2.0 * (log_factorial(big_l - am) - log_factorial(big_l + am)));
                            const f64* q = &kXiQ[static_cast<usize>((am * (kQLmax + 1) + big_l) * kXiNodes)];
                            for (usize i = 0; i < n_rows; ++i) {
                                for (usize k = 0; k < n_outer_; ++k) {
                                    x[i * n_outer_ + k] = fo[(L * nd + first + i) * n_outer_ + k] * wo_[k] * q[ko_[k]];
                                }
                            }
                            gemm_abt(n_rows, nd, n_outer_, kl, x.data(), &cu[L * nd * n_outer_], 1.0, &s[first * nd]);
                        }
                    });
                    team_.parallel_for(nd, [&](usize i) {
                        for (usize j = 0; j < nd; ++j) {
                            const f64 w = aw[i][0] * aw[j][0] + aw[i][1] * aw[j][1];
                            eloc_[dens[sel[i]].pair * n_lp_ + dens[sel[j]].pair] += w * (s[i * nd + j] + s[j * nd + i]);
                        }
                    });
                }
            }

            // ------------------------------------------------ rotate to the molecule, emit slots

            void rotate_and_emit(std::span<const i32> lut, usize n_pairs, Output& out) {
                // molecular functions: orbitals of A then B -> (orbital index, centre, local first, l, m)
                struct Mol {
                    i32 index;
                    int centre, first, l, m;
                };
                vec<Mol> mol;
                for (int c = 0; c < 2; ++c) {
                    for (const Orbital& o : orbitals_[c]) {
                        for (const Shell& s : shells_) {
                            if (s.centre == c && s.n == o.n && s.l == o.l && s.zeta == o.zeta) {
                                mol.push_back(Mol{o.index, c, s.first_local, o.l, o.m});
                                break;
                            }
                        }
                    }
                }
                const usize nm  = mol.size();
                const usize nmp = nm * (nm + 1) / 2;
                // T[mol pair] = sparse list of (local pair, coefficient)
                vec<vec<std::pair<usize, f64>>> tmat(nmp);
                const auto rcoef = [&](const Mol& u, int mprime) {
                    const int w = 2 * u.l + 1;
                    return rot_[u.l][static_cast<usize>((u.m + u.l) * w + mprime + u.l)];
                };
                for (usize nu = 0; nu < nm; ++nu) {
                    for (usize mu = 0; mu <= nu; ++mu) {
                        auto& row = tmat[nu * (nu + 1) / 2 + mu];
                        for (int a = -mol[mu].l; a <= mol[mu].l; ++a) {
                            const f64 ra = rcoef(mol[mu], a);
                            if (ra == 0.0) {
                                continue;
                            }
                            for (int b = -mol[nu].l; b <= mol[nu].l; ++b) {
                                const f64 rb = rcoef(mol[nu], b);
                                if (rb == 0.0) {
                                    continue;
                                }
                                const usize f = static_cast<usize>(mol[mu].first + a + mol[mu].l);
                                const usize g = static_cast<usize>(mol[nu].first + b + mol[nu].l);
                                row.emplace_back(lp(f, g), ra * rb);
                            }
                        }
                    }
                }
                // The molecular pairs by global pair index: taken in this order the slots come out ascending.
                struct MolPair {
                    u64   global;
                    usize p;
                    int   centres; // 0 AA, 1 AB, 2 BB
                };
                const usize  n_basis = static_cast<usize>(std::llround(std::sqrt(static_cast<f64>(lut.size()))));
                vec<MolPair> order;
                order.reserve(nmp);
                for (usize nu = 0; nu < nm; ++nu) {
                    for (usize mu = 0; mu <= nu; ++mu) {
                        order.push_back(MolPair{static_cast<u64>(lut[static_cast<usize>(mol[mu].index) * n_basis
                                                                     + static_cast<usize>(mol[nu].index)]),
                                                nu * (nu + 1) / 2 + mu, mol[mu].centre + mol[nu].centre});
                    }
                }
                std::ranges::sort(order, {}, &MolPair::global);
                const auto one_centre = [](int x, int y) { return x == y && x != 1; };
                // T in that order, as compressed rows
                vec<usize> begin(nmp + 1, 0);
                vec<usize> local;
                vec<f64>   coefficient;
                for (usize i = 0; i < nmp; ++i) {
                    for (const auto& [l, c] : tmat[order[i].p]) {
                        local.push_back(l);
                        coefficient.push_back(c);
                    }
                    begin[i + 1] = local.size();
                }
                usize                total = 0;
                std::array<usize, 3> left{0, 0, 0}; // pairs from i on, by kind
                for (const MolPair& pair : order) {
                    ++left[static_cast<usize>(pair.centres)];
                }
                for (const MolPair& pair : order) {
                    const usize count = left[0] + left[1] + left[2]
                                        - (pair.centres == 1 ? 0 : left[static_cast<usize>(pair.centres)]);
                    out.rows.push_back(Output::Run{pair.global, total});
                    total += count;
                    --left[static_cast<usize>(pair.centres)];
                }
                out.slots.resize(total);
                out.values.resize(total);
                // E_mol = T E_loc T^T, a row at a time
                team_.parallel_for(nmp, [&](usize i) {
                    vec<f64> half(n_lp_, 0.0);
                    for (usize e = begin[i]; e < begin[i + 1]; ++e) {
                        const f64* row = &eloc_[local[e] * n_lp_];
                        const f64  c   = coefficient[e];
                        for (usize k = 0; k < n_lp_; ++k) {
                            half[k] += c * row[k];
                        }
                    }
                    const u64 a  = order[i].global;
                    usize     at = out.rows[i].begin;
                    for (usize j = i; j < nmp; ++j) {
                        if (one_centre(order[i].centres, order[j].centres)) {
                            continue;
                        }
                        f64 value = 0.0;
                        for (usize e = begin[j]; e < begin[j + 1]; ++e) {
                            value += coefficient[e] * half[local[e]];
                        }
                        out.slots[at]    = a * (2 * n_pairs - a + 1) / 2 + (order[j].global - a);
                        out.values[at++] = value;
                    }
                });
            }
        };

    } // namespace

    TwoCentrePatch build_two_centre_patch(std::span<const i32> orbital_center_ids, std::span<const i16> n,
                                          std::span<const i16> l, std::span<const i16> m, std::span<const f64> zeta,
                                          std::span<const i32> center_ids, std::span<const f64> center_coordinates,
                                          std::span<const i32> pair_index_lut, usize n_pairs,
                                          const TwoCentreOptions& options) {
        const auto start     = std::chrono::steady_clock::now();
        const usize n_basis  = orbital_center_ids.size();
        const usize n_centre = center_ids.size();
        if (n.size() != n_basis || l.size() != n_basis || m.size() != n_basis || zeta.size() != n_basis
            || center_coordinates.size() != 3 * n_centre || pair_index_lut.size() != n_basis * n_basis) {
            throw std::invalid_argument("build_two_centre_patch: inconsistent array sizes");
        }
        if (options.l_max > kQLmax) {
            throw std::invalid_argument("build_two_centre_patch: l_max exceeds the generated Q table");
        }
        vec<vec<Orbital>> by_centre(n_centre);
        vec<bool>         too_high(n_centre, false);
        for (usize i = 0; i < n_basis; ++i) {
            const auto it = std::ranges::find(center_ids, orbital_center_ids[i]);
            if (it == center_ids.end()) {
                throw std::invalid_argument("build_two_centre_patch: orbital on an unknown centre");
            }
            const usize c = static_cast<usize>(it - center_ids.begin());
            by_centre[c].push_back(Orbital{static_cast<i32>(i), n[i], l[i], m[i], zeta[i]});
            too_high[c] = too_high[c] || l[i] > kTwoCentreLmax;
        }
        vec<std::pair<usize, usize>> pairs;
        TwoCentrePatch               patch;
        for (usize a = 0; a < n_centre; ++a) {
            for (usize b = a + 1; b < n_centre; ++b) {
                if (by_centre[a].empty() || by_centre[b].empty()) {
                    continue;
                }
                if (too_high[a] || too_high[b]) {
                    ++patch.skipped_pairs;
                    continue;
                }
                pairs.emplace_back(a, b);
            }
        }
        // Largest pairs first, so the tail of the queue is short.
        std::ranges::sort(pairs, [&](const auto& x, const auto& y) {
            return by_centre[x.first].size() + by_centre[x.second].size()
                   > by_centre[y.first].size() + by_centre[y.second].size();
        });
        patch.atom_pairs = pairs.size();

        const usize available = std::max<usize>(1, options.threads ? options.threads : effective_hardware_threads());
        const SingleThreadedBlasScope single_threaded_blas;
        Team                          team{available}, alone{1};
        vec<Output>                   outputs(pairs.size());
        const auto                    evaluate = [&](usize i, Team& pair_team) {
            const auto [a, b] = pairs[i];
            const std::array<vec<Orbital>, 2> orbitals{by_centre[a], by_centre[b]};
            PairEvaluator evaluator{{&center_coordinates[3 * a], &center_coordinates[3 * b]}, orbitals, options, pair_team};
            evaluator.run(pair_index_lut, n_pairs, outputs[i]);
        };
        // A pair that is more than one thread's share of the work gets every thread, one such pair after the
        // other; the rest are spread over the threads. The work grows about with the fourth power of the functions.
        const auto cost = [&](const auto& pair) {
            const f64 functions = static_cast<f64>(by_centre[pair.first].size() + by_centre[pair.second].size());
            return functions * functions * functions * functions;
        };
        f64 total_cost = 0.0;
        for (const auto& pair : pairs) {
            total_cost += cost(pair);
        }
        usize large = 0;
        while (large < pairs.size() && cost(pairs[large]) * static_cast<f64>(available) > total_cost) {
            evaluate(large++, team);
        }
        team.parallel_for(pairs.size() - large, [&](usize i) { evaluate(large + i, alone); });
        if (outputs.size() == 1) {
            patch.slots  = std::move(outputs[0].slots);
            patch.values = std::move(outputs[0].values);
        } else {
            // Merge by row of the packed triangle: only a one-centre pair's row can come from several atom pairs.
            struct Piece {
                const Output* output;
                usize         begin, end;
            };
            vec<vec<Piece>> rows(n_pairs);
            for (const Output& o : outputs) {
                for (usize i = 0; i < o.rows.size(); ++i) {
                    const usize end = i + 1 < o.rows.size() ? o.rows[i + 1].begin : o.slots.size();
                    if (end > o.rows[i].begin) {
                        rows[o.rows[i].row].push_back(Piece{&o, o.rows[i].begin, end});
                    }
                }
            }
            vec<usize> first(n_pairs + 1, 0);
            for (usize a = 0; a < n_pairs; ++a) {
                first[a + 1] = first[a];
                for (const Piece& piece : rows[a]) {
                    first[a + 1] += piece.end - piece.begin;
                }
            }
            patch.slots.resize(first[n_pairs]);
            patch.values.resize(first[n_pairs]);
            team.parallel_for(n_pairs, [&](usize a) {
                usize at = first[a];
                if (rows[a].size() == 1) {
                    const auto [o, begin, end] = rows[a][0];
                    std::copy(&o->slots[begin], &o->slots[begin] + (end - begin), &patch.slots[at]);
                    std::copy(&o->values[begin], &o->values[begin] + (end - begin), &patch.values[at]);
                    return;
                }
                vec<std::pair<u64, f64>> row;
                for (const auto& [o, begin, end] : rows[a]) {
                    for (usize i = begin; i < end; ++i) {
                        row.emplace_back(o->slots[i], o->values[i]);
                    }
                }
                std::ranges::sort(row, {}, &std::pair<u64, f64>::first);
                for (const auto& [slot, value] : row) {
                    patch.slots[at]    = slot;
                    patch.values[at++] = value;
                }
            });
        }
        patch.evaluate_ms = std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - start).count();
        return patch;
    }

} // namespace fourier_sto

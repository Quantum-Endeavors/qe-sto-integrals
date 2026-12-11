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
#include <exception>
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

        struct Output {
            vec<std::pair<u64, f64>> entries;
        };

        class PairEvaluator {
          public:
            PairEvaluator(const std::array<const f64*, 2>& centres, const std::array<vec<Orbital>, 2>& orbitals,
                          const TwoCentreOptions& options)
                : options_(options), orbitals_(orbitals) {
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
                potential_route();
                neumann_route();
                rotate_and_emit(lut, n_pairs, out);
            }

          private:
            const TwoCentreOptions&       options_;
            const std::array<vec<Orbital>, 2>& orbitals_;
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
            vec<f64>   eta_, weta_;
            usize      n_outer_ = 0, n_eta_ = 0;

            // geometry and function tables; V-points = outer x eta, X-points = (outer + panel) x eta
            struct Geom {
                vec<f64> ra, rb, ca, sa, cb, sb, jac;
            };
            Geom     gv_, gx_;
            vec<f64> fv_, fx_; // [local][point]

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
            }

            void fill_geometry(const vec<f64>& xs, Geom& g) const {
                const usize n = xs.size() * n_eta_;
                for (auto* v : {&g.ra, &g.rb, &g.ca, &g.sa, &g.cb, &g.sb, &g.jac}) {
                    v->resize(n);
                }
                const f64 h = r_ / 2;
                for (usize i = 0; i < xs.size(); ++i) {
                    const f64 x = xs[i];
                    for (usize j = 0; j < n_eta_; ++j) {
                        const f64   eta = eta_[j], ope = 1.0 + eta, ome = 1.0 - eta;
                        const usize p   = i * n_eta_ + j;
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
                fill_geometry(xo_, gv_);
                vec<f64> xall = xo_;
                xall.insert(xall.end(), xp_.begin(), xp_.end());
                fill_geometry(xall, gx_);
                tabulate(gv_, fv_);
                tabulate(gx_, fx_);
            }

            // ------------------------------------------------ (AA|BB), (AA|AB), (AB|BB)

            void potential_route() {
                const usize npv = n_outer_ * n_eta_;
                vec<f64>    wt(npv);
                for (usize i = 0; i < n_outer_; ++i) {
                    for (usize j = 0; j < n_eta_; ++j) {
                        wt[i * n_eta_ + j] = wo_[i] * weta_[j] * gv_.jac[i * n_eta_ + j];
                    }
                }
                // Angular factors N_LM P_L^|M| about each centre, L <= 6.
                std::array<vec<f64>, 2> ang;
                for (int c = 0; c < 2; ++c) {
                    ang[c].assign(static_cast<usize>((kLmaxPair + 1) * (kLmaxPair + 1)) * npv, 0.0);
                    const auto& cs = c == 0 ? gv_.ca : gv_.cb;
                    const auto& sn = c == 0 ? gv_.sa : gv_.sb;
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
                std::map<std::tuple<int, int, int>, vec<f64>> radial; // (shell1, shell2, L)
                const auto radial_of = [&](int s1, int s2, int big_l) -> const vec<f64>& {
                    auto key = std::make_tuple(std::min(s1, s2), std::max(s1, s2), big_l);
                    auto it  = radial.find(key);
                    if (it != radial.end()) {
                        return it->second;
                    }
                    const Shell& a = shells_[static_cast<usize>(s1)];
                    const Shell& b = shells_[static_cast<usize>(s2)];
                    const auto&  r = a.centre == 0 ? gv_.ra : gv_.rb;
                    vec<f64>              v(npv);
                    const f64             pre = 4.0 * kPi / (2.0 * big_l + 1.0) * sto_norm(a.n, a.zeta) * sto_norm(b.n, b.zeta);
                    const PotentialRadial potential{big_l, a.n + b.n - 2, a.zeta + b.zeta};
                    for (usize p = 0; p < npv; ++p) {
                        v[p] = pre * potential(r[p]) * wt[p];
                    }
                    return radial.emplace(key, std::move(v)).first->second;
                };

                // Column densities: every local pair, split into its azimuthal components.
                struct Column {
                    usize pair;
                    f64   c;
                    usize f, g;
                };
                std::map<int, vec<Column>> columns; // M -> columns
                for (usize g = 0; g < n_local_; ++g) {
                    for (usize f = 0; f <= g; ++f) {
                        const int cf = shells_[static_cast<usize>(local_shell_[f])].centre;
                        const int cg = shells_[static_cast<usize>(local_shell_[g])].centre;
                        if (cf == 0 && cg == 0) {
                            continue; // (AA|AA) is one-centre; (BB|AA) comes from the A rows
                        }
                        std::array<TComp, 2> comps{};
                        const int            nc = t_product(local_m_[f], local_m_[g], comps);
                        for (int i = 0; i < nc; ++i) {
                            columns[comps[i].M].push_back(Column{lp(f, g), comps[i].c, f, g});
                        }
                    }
                }

                // Rows: one-centre local pairs on A (against BB and AB) and on B (against AB).
                struct Row {
                    usize    pair;
                    int      centre;
                    vec<f64> v;
                };
                for (int big_m = -kLmaxPair; big_m <= kLmaxPair; ++big_m) {
                    auto col_it = columns.find(big_m);
                    if (col_it == columns.end()) {
                        continue;
                    }
                    vec<Row> rows;
                    for (usize g = 0; g < n_local_; ++g) {
                        for (usize f = 0; f <= g; ++f) {
                            const Shell& sf = shells_[static_cast<usize>(local_shell_[f])];
                            const Shell& sg = shells_[static_cast<usize>(local_shell_[g])];
                            if (sf.centre != sg.centre) {
                                continue;
                            }
                            vec<f64> v;
                            for (int big_l = std::abs(big_m); big_l <= sf.l + sg.l; ++big_l) {
                                const f64 gaunt = real_gaunt(sf.l, local_m_[f], sg.l, local_m_[g], big_l, big_m);
                                if (gaunt == 0.0) {
                                    continue;
                                }
                                if (v.empty()) {
                                    v.assign(npv, 0.0);
                                }
                                const vec<f64>& rad = radial_of(local_shell_[f], local_shell_[g], big_l);
                                const f64* an = &ang[sf.centre][static_cast<usize>(big_l * (kLmaxPair + 1) + std::abs(big_m)) * npv];
                                for (usize p = 0; p < npv; ++p) {
                                    v[p] += gaunt * rad[p] * an[p];
                                }
                            }
                            if (!v.empty()) {
                                rows.push_back(Row{lp(f, g), sf.centre, std::move(v)});
                            }
                        }
                    }
                    if (rows.empty()) {
                        continue;
                    }
                    const vec<Column>& cols = col_it->second;
                    vec<f64>           vr(rows.size() * npv), dc(cols.size() * npv), out(rows.size() * cols.size());
                    for (usize i = 0; i < rows.size(); ++i) {
                        std::copy(rows[i].v.begin(), rows[i].v.end(), vr.begin() + static_cast<std::ptrdiff_t>(i * npv));
                    }
                    for (usize j = 0; j < cols.size(); ++j) {
                        const f64* gf = &fv_[cols[j].f * npv];
                        const f64* gg = &fv_[cols[j].g * npv];
                        for (usize p = 0; p < npv; ++p) {
                            dc[j * npv + p] = gf[p] * gg[p] * cols[j].c;
                        }
                    }
                    gemm_abt(rows.size(), cols.size(), npv, 2.0 * kPi, vr.data(), dc.data(), 0.0, out.data());
                    for (usize i = 0; i < rows.size(); ++i) {
                        for (usize j = 0; j < cols.size(); ++j) {
                            const int cf = shells_[static_cast<usize>(local_shell_[cols[j].f])].centre;
                            const int cg = shells_[static_cast<usize>(local_shell_[cols[j].g])].centre;
                            const bool col_ab = cf != cg;
                            // A rows take BB and AB columns; B rows only AB columns.
                            if (rows[i].centre == 1 && !col_ab) {
                                continue;
                            }
                            const usize a = rows[i].pair, b = cols[j].pair;
                            eloc_[a * n_lp_ + b] += out[i * cols.size() + j];
                            eloc_[b * n_lp_ + a] = eloc_[a * n_lp_ + b];
                        }
                    }
                }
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
                        Density d{f, g, lp(f, g), {}, 0};
                        d.nc = t_product(local_m_[f], local_m_[g], d.comps);
                        dens.push_back(d);
                    }
                }
                vec<f64> pbar(nl * n_eta_);
                vec<f64> pxi(nl * xp_.size());
                vec<f64> h(nxa * n_eta_), b(nxa * nl);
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
                    for (usize di = 0; di < nd; ++di) {
                        const Density& d = dens[sel[di]];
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
                    }
                    // S[d1][d2] = sum_L K_L int int F1 F2 P(xi<) Q(xi>)
                    vec<f64> s(nd * nd, 0.0), x(nd * n_outer_), t(nd * nd);
                    for (int big_l = am; big_l <= lmax; ++big_l) {
                        const usize L = static_cast<usize>(big_l);
                        const f64   kl = (2.0 / r_) * (2.0 * big_l + 1.0) * (am == 0 ? 1.0 : 2.0) * (am % 2 ? -1.0 : 1.0)
                                       * std::exp(2.0 * (log_factorial(big_l - am) - log_factorial(big_l + am)));
                        const f64* q = &kXiQ[static_cast<usize>((am * (kQLmax + 1) + big_l) * kXiNodes)];
                        for (usize di = 0; di < nd; ++di) {
                            for (usize k = 0; k < n_outer_; ++k) {
                                x[di * n_outer_ + k] = fo[(L * nd + di) * n_outer_ + k] * wo_[k] * q[ko_[k]];
                            }
                        }
                        gemm_abt(nd, nd, n_outer_, 1.0, x.data(), &cu[L * nd * n_outer_], 0.0, t.data());
                        for (usize i = 0; i < nd; ++i) {
                            for (usize j = 0; j < nd; ++j) {
                                s[i * nd + j] += kl * (t[i * nd + j] + t[j * nd + i]);
                            }
                        }
                    }
                    for (usize i = 0; i < nd; ++i) {
                        for (usize j = 0; j < nd; ++j) {
                            const f64 w = aw[i][0] * aw[j][0] + aw[i][1] * aw[j][1];
                            eloc_[dens[sel[i]].pair * n_lp_ + dens[sel[j]].pair] += w * s[i * nd + j];
                        }
                    }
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
                // X = E_loc T^T  (n_lp x nmp), then E_mol rows on demand.
                vec<f64> xmat(n_lp_ * nmp, 0.0);
                for (usize q = 0; q < nmp; ++q) {
                    for (const auto& [lq, c] : tmat[q]) {
                        for (usize lp_i = 0; lp_i < n_lp_; ++lp_i) {
                            xmat[lp_i * nmp + q] += c * eloc_[lp_i * n_lp_ + lq];
                        }
                    }
                }
                const usize m_pairs = n_pairs;
                const usize n_basis = static_cast<usize>(std::llround(std::sqrt(static_cast<f64>(lut.size()))));
                vec<f64>    erow(nmp);
                for (usize nu = 0; nu < nm; ++nu) {
                    for (usize mu = 0; mu <= nu; ++mu) {
                        const usize p = nu * (nu + 1) / 2 + mu;
                        std::fill(erow.begin(), erow.end(), 0.0);
                        for (const auto& [lp_i, c] : tmat[p]) {
                            const f64* xr = &xmat[lp_i * nmp];
                            for (usize q = 0; q < nmp; ++q) {
                                erow[q] += c * xr[q];
                            }
                        }
                        const int  cp     = mol[mu].centre + mol[nu].centre; // 0 AA, 1 AB, 2 BB
                        const i32  gp     = lut[static_cast<usize>(mol[mu].index) * n_basis
                                           + static_cast<usize>(mol[nu].index)];
                        for (usize sg = 0; sg < nm; ++sg) {
                            for (usize la = 0; la <= sg; ++la) {
                                const usize q = sg * (sg + 1) / 2 + la;
                                if (q < p) {
                                    continue;
                                }
                                const int cq = mol[la].centre + mol[sg].centre;
                                if ((cp == 0 && cq == 0) || (cp == 2 && cq == 2)) {
                                    continue; // one-centre quartet
                                }
                                const i32 gq = lut[static_cast<usize>(mol[la].index) * n_basis
                                                   + static_cast<usize>(mol[sg].index)];
                                const u64 a = static_cast<u64>(std::min(gp, gq)), b = static_cast<u64>(std::max(gp, gq));
                                const u64 slot = a * (2 * m_pairs - a + 1) / 2 + (b - a);
                                out.entries.emplace_back(slot, erow[q]);
                            }
                        }
                    }
                }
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

        const usize threads = std::max<usize>(1, std::min(options.threads ? options.threads : effective_hardware_threads(),
                                                          std::max<usize>(pairs.size(), 1)));
        const SingleThreadedBlasScope single_threaded_blas;
        std::atomic<usize>            next{0};
        vec<Output>                   outputs(threads);
        std::mutex                    error_mutex;
        std::exception_ptr            error;
        const auto                    worker = [&](usize t) {
            try {
                for (usize i = next++; i < pairs.size(); i = next++) {
                    const auto [a, b] = pairs[i];
                    std::array<vec<Orbital>, 2> orbitals{by_centre[a], by_centre[b]};
                    PairEvaluator evaluator{{&center_coordinates[3 * a], &center_coordinates[3 * b]}, orbitals, options};
                    evaluator.run(pair_index_lut, n_pairs, outputs[t]);
                }
            } catch (...) {
                const std::lock_guard lock{error_mutex};
                error = std::current_exception();
                next  = pairs.size();
            }
        };
        vec<std::thread> pool;
        for (usize t = 1; t < threads; ++t) {
            pool.emplace_back(worker, t);
        }
        worker(0);
        for (auto& thread : pool) {
            thread.join();
        }
        if (error) {
            std::rethrow_exception(error);
        }
        usize total = 0;
        for (const auto& o : outputs) {
            total += o.entries.size();
        }
        vec<std::pair<u64, f64>> all;
        all.reserve(total);
        for (auto& o : outputs) {
            all.insert(all.end(), o.entries.begin(), o.entries.end());
            vec<std::pair<u64, f64>>().swap(o.entries);
        }
        std::ranges::sort(all, {}, &std::pair<u64, f64>::first);
        patch.slots.resize(all.size());
        patch.values.resize(all.size());
        for (usize i = 0; i < all.size(); ++i) {
            patch.slots[i]  = all[i].first;
            patch.values[i] = all[i].second;
        }
        patch.evaluate_ms = std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - start).count();
        return patch;
    }

} // namespace fourier_sto

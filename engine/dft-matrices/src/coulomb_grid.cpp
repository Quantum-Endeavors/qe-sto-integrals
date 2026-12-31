#include "sto_dft/coulomb_grid.hpp"

#include <cblas.h>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace sto_dft {

    HarmonicTable::HarmonicTable(int degree) : degree_(degree) {
        const usize stride = static_cast<usize>(degree) + 1;
        a_.assign(stride * stride, 0.0);
        b_.assign(stride * stride, 0.0);
        for (int m = 0; m <= degree; ++m) {
            const usize mm    = static_cast<usize>(m);
            a_[mm * stride + mm] = m > 0 ? std::sqrt((2.0 * m + 1.0) / (2.0 * m)) : 0.0; // P_mm / (sin P_(m-1)(m-1))
            for (int l = m + 1; l <= degree; ++l) {
                const f64   l2 = static_cast<f64>(l) * l, m2 = static_cast<f64>(m) * m, k2 = (l - 1.0) * (l - 1.0);
                const usize at = static_cast<usize>(l) * stride + mm;
                a_[at]         = std::sqrt((4.0 * l2 - 1.0) / (l2 - m2));
                b_[at]         = l > m + 1 ? std::sqrt((k2 - m2) / (4.0 * k2 - 1.0)) : 0.0;
            }
        }
    }

    RadialShells::RadialShells(const GridShells& origin) : scale_(origin.scale) {
        if (origin.radial < kStencil || origin.shells.empty())
            throw std::invalid_argument("the Coulomb potential needs a grid of shells around atoms");
        for (int i = 0; i < origin.radial; ++i) {
            radius_.push_back(origin.shells[static_cast<usize>(i)].radius);
            angle_.push_back(radial_angle(scale_, radius_.back()));
        }
    }

    namespace {

        /** j_0(x) .. j_degree(x). */
        void spherical_bessel(int degree, f64 x, std::span<f64> out) {
            std::ranges::fill(out, 0.0);
            if (x < 1e-8) {
                out[0] = 1.0;
                return;
            }
            // downwards from where j is negligible, scaled by whichever of j_0 and j_1 is not near a zero
            f64       above = 0.0, here = 1e-280;
            const int start = std::max(degree, static_cast<int>(x)) + 20 + static_cast<int>(std::sqrt(60.0 * std::max<f64>(degree, x)));
            f64       j1    = 0.0;
            for (int l = start; l > 0; --l) {
                const f64 below = (2.0 * l + 1.0) / x * here - above;
                if (l <= degree) out[static_cast<usize>(l)] = here;
                if (l == 1) j1 = here;
                above = here;
                here  = below;
                if (std::abs(here) > 1e200) {
                    here *= 1e-200;
                    above *= 1e-200;
                    j1 *= 1e-200;
                    for (int k = l; k <= degree; ++k) out[static_cast<usize>(k)] *= 1e-200;
                }
            }
            out[0]             = here;
            const f64 exact0   = std::sin(x) / x, exact1 = (exact0 - std::cos(x)) / x;
            const f64 rescale  = std::abs(exact0) > std::abs(exact1) ? exact0 / here : exact1 / j1;
            for (f64& v : out) v *= rescale;
        }

        /** A point between two shells, where the interpolated function is integrated. */
        struct Node {
            f64           radius, weight; // of the integral over r^2 dr
            RadialStencil stencil;
        };

        vec<Node> integration_nodes(const RadialView& shells) {
            constexpr int kOrder = 8;
            vec<f64>      x, w;
            gauss_legendre(kOrder, x, w);
            vec<Node> nodes;
            // inside the first shell and outside the last there is nothing to integrate
            for (int i = 0; i + 1 < shells.count; ++i)
                for (int k = 0; k < kOrder; ++k) {
                    const f64 half  = 0.5 * (shells.angle[i + 1] - shells.angle[i]);
                    const f64 angle = shells.angle[i] + half * (x[static_cast<usize>(k)] + 1.0);
                    const f64 sine = std::sin(0.5 * angle), cosine = std::cos(0.5 * angle), t = sine * sine;
                    const f64 rest  = cosine * cosine * (1.0 + t + t * t); // 1 - t^3
                    const f64 r     = -shells.scale * (t < 0.5 ? std::log1p(-t * t * t) : std::log(rest));
                    const f64 slope = shells.scale * 3.0 * t * t / rest * sine * cosine;
                    Node      node{r, half * w[static_cast<usize>(k)] * slope * r * r, radial_stencil(shells, r)};
                    nodes.push_back(node);
                }
            return nodes;
        }

        /**
         * The matrix for l = 0 and 1/r12 with the integrand interpolated between all shells at once instead of kStencil of
         * them: C[i, j] = int_0^t_i L_j dt with Lagrange's polynomials on the Gauss-Legendre nodes t_j. What limits the
         * other is the core of a heavy atom, and that is spherical.
         */
        void spherical_potential_matrix(const RadialView& shells, f64 factor, std::span<f64> out) {
            const usize n = static_cast<usize>(shells.count);
            vec<f64>    x, w, p(n * (n + 1)), near(n), far(n); // p: P_k(x_i)
            gauss_legendre(shells.count, x, w);
            for (usize i = 0; i < n; ++i) {
                f64* row = p.data() + i * (n + 1);
                row[0]   = 1.0;
                row[1]   = x[i];
                for (usize k = 1; k < n; ++k) row[k + 1] = ((2.0 * static_cast<f64>(k) + 1.0) * x[i] * row[k] - static_cast<f64>(k) * row[k - 1]) / (static_cast<f64>(k) + 1.0);
                const f64 t = 0.5 * (x[i] + 1.0), r = shells.radius[i], slope = shells.scale * 3.0 * t * t / (1.0 - t * t * t);
                far[i]  = slope * r;
                near[i] = far[i] * r;
            }
            for (usize i = 0; i < n; ++i)
                for (usize j = 0; j < n; ++j) {
                    const f64 *a = p.data() + i * (n + 1), *b = p.data() + j * (n + 1);
                    f64        below = x[i] + 1.0;
                    for (usize k = 1; k < n; ++k) below += b[k] * (a[k + 1] - a[k - 1]);
                    below *= 0.25 * w[j]; // the integral from 0 to t_i
                    out[i * n + j] = factor * 4.0 * std::numbers::pi * (below * near[j] / shells.radius[i] + (0.5 * w[j] - below) * far[j]);
                }
        }

    } // namespace

    vec<f64> radial_potential_matrices(const RadialShells& shells, int degree, const Interaction& interaction) {
        const RadialView radial = shells.view();
        const usize      n = static_cast<usize>(radial.count), degrees = static_cast<usize>(degree) + 1;
        const vec<Node>  nodes = integration_nodes(radial);
        vec<f64>         out(degrees * n * n, 0.0);
        if (interaction.full != 0.0) {
#pragma omp parallel for
            for (i64 ii = 0; ii < static_cast<i64>(n); ++ii) {
                const usize i  = static_cast<usize>(ii);
                const f64   ri = radial.radius[i];
                for (const Node& node : nodes) {
                    const f64 low = std::min(ri, node.radius), high = std::max(ri, node.radius);
                    f64       power = interaction.full * 4.0 * std::numbers::pi * node.weight / high;
                    for (usize l = 0; l < degrees; ++l, power *= low / high) {
                        f64* row = out.data() + (l * n + i) * n + node.stencil.first;
                        for (usize s = 0; s < kStencil; ++s) row[s] += power / (2.0 * static_cast<f64>(l) + 1.0) * node.stencil.weight[s];
                    }
                }
            }
            spherical_potential_matrix(radial, interaction.full, std::span{out}.first(n * n));
        }
        if (interaction.long_range != 0.0) {
            // erf(omega r12) / r12 = 8 sum_lm Y Y int exp(-k^2 / 4 omega^2) j_l(k r1) j_l(k r2) dk
            const f64   top     = 12.0 * interaction.omega; // the factor is 2e-16 there
            const usize momenta = 80 + static_cast<usize>(top * radial.radius[n - 1]);
            vec<f64>    x, w;
            gauss_legendre(static_cast<int>(momenta), x, w);
            vec<f64> at_shell(degrees * momenta * n), integrated(degrees * momenta * n, 0.0);
#pragma omp parallel
            {
                vec<f64> j(degrees);
#pragma omp for schedule(static)
                for (i64 kk = 0; kk < static_cast<i64>(momenta); ++kk) {
                    const usize q = static_cast<usize>(kk);
                    const f64   k = 0.5 * top * (x[q] + 1.0);
                    const f64   c = interaction.long_range * 8.0 * 0.5 * top * w[q] * std::exp(-k * k / (4.0 * interaction.omega * interaction.omega));
                    for (usize i = 0; i < n; ++i) {
                        spherical_bessel(degree, k * radial.radius[i], j);
                        for (usize l = 0; l < degrees; ++l) at_shell[(l * momenta + q) * n + i] = c * j[l];
                    }
                    for (const Node& node : nodes) {
                        spherical_bessel(degree, k * node.radius, j);
                        for (usize l = 0; l < degrees; ++l) {
                            f64* row = integrated.data() + (l * momenta + q) * n + node.stencil.first;
                            for (usize s = 0; s < kStencil; ++s) row[s] += node.weight * j[l] * node.stencil.weight[s];
                        }
                    }
                }
            }
            const int ni = static_cast<int>(n);
            for (usize l = 0; l < degrees; ++l)
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, ni, ni, static_cast<int>(momenta), 1.0,
                            at_shell.data() + l * momenta * n, ni, integrated.data() + l * momenta * n, ni, 1.0,
                            out.data() + l * n * n, ni);
        }
        return out;
    }

    int expansion_degree(const AngularRule& rule) { return rule.degree / 2; }

    vec<f64> density_partition(const Molecule& molecule, const Grid& grid, const BeckeEvaluator& becke) {
        vec<f64>  share(grid.size(), 1.0);
        const int atoms = molecule.atoms();
        if (atoms == 1) return share;
        const BeckeTables tables = becke_tables(molecule);
        const vec<f64>    midway(tables.adjust.size(), 0.0);
        vec<i32>          owner(grid.size());
        for (usize p = 0; p < owner.size(); ++p) owner[p] = grid.origin.atom(p);
        becke({.atoms = atoms, .centers = molecule.coordinates, .inverse_distance = tables.inverse_distance, .adjust = midway,
               .points = grid.points, .owner = owner, .steps = 4},
              share);
        return share;
    }

    PoissonSolver::PoissonSolver(std::shared_ptr<const Grid> grid, vec<f64> share, const Interaction& interaction) :
        grid_(std::move(grid)), share_(std::move(share)), atoms_(0), degree_([&] {
            int degree = 0;
            for (const AngularRule& rule : grid_->origin.rules) degree = std::max(degree, expansion_degree(rule));
            return degree;
        }()),
        harmonics_(degree_), shells_(grid_->origin), matrices_(radial_potential_matrices(shells_, degree_, interaction)) {
        atoms_            = static_cast<int>(grid_->origin.shells.size()) / grid_->origin.radial;
        const usize width = static_cast<usize>(harmonics_.width());
        for (const AngularRule& rule : grid_->origin.rules) {
            vec<f64> table(rule.size() * width, 0.0);
            for (usize k = 0; k < rule.size(); ++k)
                for_each_harmonic(harmonics_.view(), expansion_degree(rule), rule.points[3 * k], rule.points[3 * k + 1],
                                  rule.points[3 * k + 2],
                                  [&](int l, int m, f64 y) { table[k * width + static_cast<usize>(l * l + l + m)] = rule.weights[k] * y; });
            projection_.push_back(std::move(table));
        }

        const GridShells& origin = grid_->origin;
        const usize       count = origin.shells.size(), radial = static_cast<usize>(origin.radial);
        start_.assign(count + 1, 0);
        for (usize s = 0; s < count; ++s) start_[s + 1] = start_[s] + origin.rules[static_cast<usize>(origin.shells[s].rule)].size();
        vec<usize> present(count, 0);
        for (const i32 s : origin.shell) ++present[static_cast<usize>(s)];
        stand_in_.assign(count, -1);
        for (usize a = 0; a < count; a += radial) {
            usize first = a;
            while (first < a + radial && present[first] != start_[first + 1] - start_[first]) ++first;
            for (usize s = a; s < first && first < a + radial; ++s) stand_in_[s] = static_cast<i32>(first);
        }
    }

    PotentialExpansion PoissonSolver::solve(std::span<const f64> density) const {
        const GridShells& origin = grid_->origin;
        const usize       points = grid_->size(), shells = origin.shells.size(), radial = static_cast<usize>(origin.radial);
        const usize       width = static_cast<usize>(harmonics_.width());
        if (density.size() != points) throw std::invalid_argument("the density belongs to another grid");

        // the atom's share of the density, back on the full product grid
        vec<f64> values(start_.back(), 0.0);
        for (usize p = 0; p < points; ++p) {
            const usize s = static_cast<usize>(origin.shell[p]), k = static_cast<usize>(origin.direction[p]);
            values[start_[s] + k] = density[p] * share_[p];
        }

        vec<f64> moments(shells * width);
        for (usize s = 0, end = 0; s < shells; s = end) { // shells with the same rule at a time
            const i32 rule = origin.shells[s].rule;
            for (end = s + 1; end < shells && origin.shells[end].rule == rule;) ++end;
            const int size = static_cast<int>(origin.rules[static_cast<usize>(rule)].size());
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, static_cast<int>(end - s), static_cast<int>(width), size, 1.0,
                        values.data() + start_[s], size, projection_[static_cast<usize>(rule)].data(), static_cast<int>(width), 0.0,
                        moments.data() + s * width, static_cast<int>(width));
        }
        for (usize s = 0; s < shells; ++s) {
            if (stand_in_[s] < 0) continue;
            std::fill_n(moments.data() + s * width, width, 0.0);
            moments[s * width] = moments[static_cast<usize>(stand_in_[s]) * width];
        }

        PotentialExpansion out;
        out.u.resize(shells * width);
        out.degree.assign(shells, 0);
#pragma omp parallel for collapse(2) schedule(dynamic)
        for (int a = 0; a < atoms_; ++a)
            for (int l = 0; l <= degree_; ++l) {
                const usize first = static_cast<usize>(a) * radial * width, l2 = static_cast<usize>(l * l);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasTrans, 2 * l + 1, static_cast<int>(radial), static_cast<int>(radial), 1.0,
                            moments.data() + first + l2, static_cast<int>(width), matrices_.data() + static_cast<usize>(l) * radial * radial,
                            static_cast<int>(radial), 0.0, out.u.data() + first + l2 * radial, static_cast<int>(radial));
            }
        for (usize s = 0; s < shells; ++s) {
            const f64* u    = out.u.data() + s / radial * radial * width + s % radial;
            f64        rest = 0.0; // bound of everything above degree l, by the addition theorem
            for (int l = degree_; l > 0; --l) {
                f64 square = 0.0;
                for (usize i = static_cast<usize>(l * l); i < static_cast<usize>((l + 1) * (l + 1)); ++i) square += u[i * radial] * u[i * radial];
                rest += std::sqrt(square * (2.0 * l + 1.0) / (4.0 * std::numbers::pi));
                if (rest > kExpansionCutoff) {
                    out.degree[s] = l;
                    break;
                }
            }
        }
        return out;
    }

    namespace {

        class HostCoulombGrid final : public CoulombGrid {
          public:
            HostCoulombGrid(const Molecule& molecule, std::shared_ptr<const Grid> grid, const Interaction& interaction) :
                grid_(grid), centers_(molecule.coordinates),
                solver_(grid, density_partition(molecule, *grid, becke_weights_host), interaction) { }

            void build(std::span<const f64> density, std::span<f64> potential) override {
                const PotentialExpansion expansion = solver_.solve(density);
                const HarmonicView       harmonics = solver_.harmonics().view();
                const RadialView         radial    = solver_.shells().view();
                const usize per_atom = static_cast<usize>(radial.count), width = static_cast<usize>(solver_.harmonics().width());
#pragma omp parallel for schedule(dynamic, 256)
                for (i64 pp = 0; pp < static_cast<i64>(grid_->size()); ++pp) {
                    const usize p   = static_cast<usize>(pp);
                    const f64*  r   = grid_->points.data() + 3 * p;
                    f64         sum = 0.0;
                    for (usize a = 0; a < static_cast<usize>(solver_.atoms()); ++a)
                        sum += atom_potential(harmonics, radial, expansion.u.data() + a * per_atom * width,
                                              expansion.degree.data() + a * per_atom, r[0] - centers_[3 * a],
                                              r[1] - centers_[3 * a + 1], r[2] - centers_[3 * a + 2]);
                    potential[p] = sum;
                }
            }

          private:
            std::shared_ptr<const Grid> grid_;
            vec<f64>                    centers_;
            PoissonSolver               solver_;
        };

    } // namespace

    std::unique_ptr<CoulombGrid> make_host_coulomb_grid(const Molecule& molecule, std::shared_ptr<const Grid> grid,
                                                        const Interaction& interaction) {
        return std::make_unique<HostCoulombGrid>(molecule, std::move(grid), interaction);
    }

} // namespace sto_dft

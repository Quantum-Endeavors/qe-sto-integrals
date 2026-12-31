/*
 * The terms of the forces, each against differences of the energy it is the derivative of, for one fixed density
 * matrix over Slater functions s to f. The functional's part is the exact derivative of what the grid
 * integrates, so it must agree whatever the grid; the electrostatic part agrees within the grid's error.
 *
 *   test_forces host|cuda <reference.h5>
 */

#include "sto_core/same_center.hpp"
#include "sto_core/two_center.hpp"
#include "sto_dft/exchange_forces.hpp"
#include "sto_dft/files.hpp"
#include "sto_dft/matrix_builder.hpp"
#include "sto_dft/spin_density.hpp"
#include "test_backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

using namespace sto_dft;

namespace {

    int failures = 0;

    void report(const std::string& what, f64 error, f64 allowed) {
        std::printf("%s %-58s %.2e (allowed %.0e)\n", error <= allowed ? "ok  " : "FAIL", what.c_str(), error, allowed);
        failures += error <= allowed ? 0 : 1;
    }

    struct Shell {
        int atom, n, l;
        f64 zeta;
    };

    /** Three atoms of different kinds without symmetry; made-up exponents. */
    struct System {
        Molecule molecule{{8, 1, 6}, {0.0, 0.1, 0.0, 1.3, 1.1, -0.4, -1.2, 0.5, 1.9}};
        vec<i32> atom, quantum;
        vec<f64> zeta, density;

        System() {
            const Shell shells[] = {{0, 1, 0, 7.5}, {0, 2, 0, 2.3}, {0, 2, 1, 2.1}, {0, 3, 2, 1.9}, {1, 1, 0, 1.2}, {1, 2, 1, 1.4},
                                    {2, 1, 0, 5.6}, {2, 2, 0, 1.6}, {2, 2, 1, 1.5}, {2, 4, 3, 2.2}};
            for (const Shell& s : shells)
                for (int m = -s.l; m <= s.l; ++m) {
                    atom.push_back(s.atom);
                    quantum.insert(quantum.end(), {s.n, s.l, m});
                    zeta.push_back(s.zeta);
                }
            // positive, not self-consistent, and nothing in it is spherical
            const usize n = atom.size();
            density.assign(n * n, 0.0);
            for (usize orbital = 0; orbital < 8; ++orbital) {
                vec<f64> c(n);
                for (usize i = 0; i < n; ++i) c[i] = (i == orbital * n / 8 ? 0.9 : 0.0) + 0.12 * std::sin(1.0 + 3.7 * static_cast<f64>(i * orbital + i));
                for (usize i = 0; i < n; ++i)
                    for (usize j = 0; j < n; ++j) density[i * n + j] += 2.0 * c[i] * c[j];
            }
        }

        /** With other orbitals for each spin, and more of them for one. */
        [[nodiscard]] System open_shell() const {
            System      out = *this;
            const usize n   = size();
            out.density.assign(2 * n * n, 0.0);
            for (usize spin = 0; spin < 2; ++spin)
                for (usize orbital = 0; orbital < (spin == 0 ? 8 : 5); ++orbital) {
                    vec<f64> c(n);
                    for (usize i = 0; i < n; ++i)
                        c[i] = (i == orbital * n / 8 ? 0.9 : 0.0) + 0.12 * std::sin(1.0 + static_cast<f64>(spin) + 3.7 * static_cast<f64>(i * orbital + i));
                    for (usize i = 0; i < n; ++i)
                        for (usize j = 0; j < n; ++j) out.density[(spin * n + i) * n + j] += c[i] * c[j];
                }
            return out;
        }

        [[nodiscard]] int   spins() const { return static_cast<int>(spin_count(density, size())); }
        [[nodiscard]] Basis basis() const { return make_slater_basis(molecule, atom, quantum, zeta); }
        [[nodiscard]] usize size() const { return atom.size(); }
        [[nodiscard]] System moved(usize coordinate, f64 by) const {
            System out = *this;
            out.molecule.coordinates[coordinate] += by;
            return out;
        }
        void overlap_kinetic(vec<f64>& s, vec<f64>& t) const {
            const auto norm = [&](usize i) { return std::pow(2.0 * zeta[i], quantum[3 * i] + 0.5) / std::sqrt(std::tgamma(2.0 * quantum[3 * i] + 1.0)); };
            const usize n = size();
            s.assign(n * n, 0.0);
            t.assign(n * n, 0.0);
            for (usize i = 0; i < n; ++i)
                for (usize j = 0; j < n; ++j) {
                    const i32 *a = &quantum[3 * i], *b = &quantum[3 * j];
                    if (atom[i] != atom[j]) // blocks on one atom do not change
                        sto_core::two_center_overlap_kinetic(a[0], a[1], a[2], zeta[i], norm(i), &molecule.coordinates[3 * atom[i]], b[0], b[1],
                                                             b[2], zeta[j], norm(j), &molecule.coordinates[3 * atom[j]], s[i * n + j], t[i * n + j]);
                }
        }
    };

    f64 trace(const vec<f64>& a, const vec<f64>& b) {
        f64 sum = 0.0;
        for (usize i = 0; i < a.size(); ++i) sum += a[i] * b[i];
        return sum;
    }

    /** dE/d(every coordinate) from the energies at displacements of the system, to fourth order in `h`. */
    template<typename Energy>
    vec<f64> differences(const System& system, f64 h, Energy&& energy) {
        vec<f64> out;
        for (usize c = 0; c < system.molecule.coordinates.size(); ++c) {
            const auto at = [&](f64 by) { return energy(system.moved(c, by)); };
            out.push_back((8.0 * (at(h) - at(-h)) - (at(2.0 * h) - at(-2.0 * h))) / (12.0 * h));
        }
        return out;
    }

    f64 largest_difference(const vec<f64>& a, const vec<f64>& b) {
        f64 worst = 0.0;
        for (usize i = 0; i < a.size(); ++i) worst = std::max(worst, std::abs(a[i] - b[i]));
        return worst;
    }

    std::shared_ptr<const Grid> make_grid(const Molecule& molecule, const char* preset) {
        return std::make_shared<const Grid>(build_grid(molecule, grid_preset(preset)));
    }

    /** Energies of the density matrix on a grid of its own, always with the host engine. */
    GridEnergies grid_energies(const System& system, const std::shared_ptr<const Functional>& functional, const char* preset, bool coulomb) {
        const Basis basis = system.basis();
        GridSetup   setup{basis, make_grid(system.molecule, preset), nullptr, cutoff_radii(basis, 1e-13)};
        if (coulomb) setup.coulomb = make_host_coulomb_grid(system.molecule, setup.semilocal);
        vec<f64> v(system.density.size());
        return make_host_grid_potential(std::move(setup), functional)->build(system.density, v);
    }

    /** tr D V_ne on a grid. */
    f64 attraction(const System& system, const char* preset) {
        const Basis basis = system.basis();
        const auto  grid  = make_grid(system.molecule, preset);
        const auto  nuclei = nuclear_potential(system.molecule, *grid);
        const auto  view  = basis.view();
        const usize n     = system.size();
        f64         sum   = 0.0;
#pragma omp parallel for reduction(+ : sum)
        for (i64 p = 0; p < static_cast<i64>(grid->size()); ++p) {
            const f64* r = grid->points.data() + 3 * p;
            vec<f64>   phi(n);
            for (usize i = 0; i < n; ++i) phi[i] = evaluate(view, static_cast<int>(i), r[0], r[1], r[2]).v;
            f64 rho = 0.0;
            for (usize i = 0; i < n; ++i)
                for (usize j = 0; j < n; ++j) rho += phi[i] * system.density[i * n + j] * phi[j];
            sum += grid->weights[static_cast<usize>(p)] * rho * nuclei[static_cast<usize>(p)];
        }
        return sum;
    }

    /** The gradient on the setup's grids, after the matrix that has to come first. */
    GridGradient grid_gradient(ForceSetup setup, const std::string& functional, const vec<f64>& density, bool cuda) {
        const int  spins = static_cast<int>(spin_count(density, static_cast<usize>(setup.basis.size())));
        const auto f     = std::make_shared<const Functional>(functional, cuda, spins);
        GridSetup  same{setup.basis, setup.grid, setup.nonlocal, setup.cutoff};
        vec<f64>   v(density.size());
        const auto run = [&](GridPotential& potential, GridForces& forces) {
            potential.build(density, v);
            const GridFields fields = potential.fields(false), nonlocal = setup.nonlocal ? potential.fields(true) : GridFields{};
            return forces.build(density, fields, &nonlocal);
        };
#ifdef STO_DFT_HAVE_CUDA
        if (cuda) return run(*make_cuda_grid_potential(std::move(same), f), *make_cuda_grid_forces(setup, f));
#endif
        return run(*make_host_grid_potential(std::move(same), f), *make_host_grid_forces(setup, f));
    }

    ExchangeGradient exchange_gradient(ForceSetup setup, const Interaction& interaction, const vec<f64>& density, [[maybe_unused]] bool cuda) {
#ifdef STO_DFT_HAVE_CUDA
        if (cuda) return make_cuda_exchange_forces(std::move(setup), interaction)->build(density);
#endif
        return make_host_exchange_forces(std::move(setup), interaction)->build(density);
    }

} // namespace

int main(int argc, char** argv) {
    BuilderOptions options;
    if (argc != 3) return 2;
    if (!select_backend(argv[1], options)) return 77;
    const bool   cuda = options.backend == Backend::cuda;
    const System system;
    const usize  n = system.size();

    if (!cuda) {
        vec<f64> weighted(n * n);
        for (usize i = 0; i < n; ++i)
            for (usize j = 0; j < n; ++j) weighted[i * n + j] = std::cos(static_cast<f64>(i + j)) - 0.3 * static_cast<f64>(i == j);
        const vec<f64> got  = overlap_kinetic_gradient(system.molecule, system.basis(), system.density, weighted);
        const vec<f64> want = differences(system, 0.01, [&](const System& x) {
            vec<f64> s, t;
            x.overlap_kinetic(s, t);
            return trace(x.density, t) - trace(weighted, s);
        });
        report("overlap and kinetic energy", largest_difference(got, want), 2e-7);
        report("nuclear repulsion", largest_difference(nuclear_repulsion(system.molecule).gradient, differences(system, 0.01, [](const System& x) {
                   return nuclear_repulsion(x.molecule).energy;
               })), 1e-7);
    }

    const System open = system.open_shell();
    // all functionals' derivatives of what they integrate on the grid, VV10 with a grid of its own
    for (const System& small : {system, open}) {
        const auto wb97m = std::make_shared<const Functional>("wb97m-v", false, small.spins());
        const auto   grids = [&](const System& x) {
            const GridShape shape{.radial = 30, .angular = 86};
            return std::pair{std::make_shared<const Grid>(build_grid(x.molecule, shape)),
                             std::make_shared<const Grid>(build_grid(x.molecule, {.radial = 20, .angular = 50}))};
        };
        const auto [grid, nonlocal] = grids(small);
        const auto   cutoff = cutoff_radii(small.basis(), 1e-13);
        const auto   got    = grid_gradient({small.molecule, small.basis(), grid, cutoff, nonlocal}, "wb97m-v", small.density, cuda);
        report(std::string{"wb97m-v with VV10 on tiny grids"} + (small.spins() == 2 ? ", open shell" : ""), largest_difference(got.functional, differences(small, 0.004, [&](const System& x) {
                   const auto   moved = grids(x);
                   vec<f64>     v(x.density.size());
                   const auto   e = make_host_grid_potential({x.basis(), moved.first, moved.second, cutoff}, wb97m)->build(x.density, v);
                   return e.semilocal + e.nonlocal;
               })), 1e-7);
    }

    const auto forces = [&](const char* functional, const char* preset, const vec<f64>& density) {
        ForceSetup setup{system.molecule, system.basis(), make_grid(system.molecule, preset), cutoff_radii(system.basis(), 1e-13)};
        return grid_gradient(std::move(setup), functional, density, cuda);
    };
    for (const char* name : {"pbe", "r2scan"}) {
        const auto host = std::make_shared<const Functional>(name);
        report(std::string{name} + " on a coarse grid", largest_difference(forces(name, "coarse", system.density).functional, differences(system, 0.004, [&](const System& x) {
                   return grid_energies(x, host, "coarse", false).semilocal;
               })), 1e-7);
    }
    {
        const auto host = std::make_shared<const Functional>("r2scan", false, 2);
        report("r2scan on a coarse grid, open shell", largest_difference(forces("r2scan", "coarse", open.density).functional, differences(open, 0.004, [&](const System& x) {
                   return grid_energies(x, host, "coarse", false).semilocal;
               })), 1e-7);
        // the electrons repel each other whatever their spin
        const vec<f64> total = total_density(open.density, 2);
        report("electrostatics of both spins together", largest_difference(forces("pbe", "coarse", open.density).electrostatic,
                                                                           forces("pbe", "coarse", total).electrostatic), 1e-10);
        const vec<f64> w(open.density.begin(), open.density.end()), weighted = energy_weighted_density(open.density, w, 2);
        vec<f64>       sum(n * n, 0.0);
        for (usize s = 0; s < 2; ++s) { // D^3 of each spin
            const auto     d     = of_spin(std::span{w}, 2, s);
            vec<f64>       twice(d.begin(), d.end());
            for (f64& x : twice) x *= 2.0;
            const vec<f64> one = energy_weighted_density(twice, twice);
            for (usize i = 0; i < n * n; ++i) sum[i] += one[i] / 4.0;
        }
        report("energy-weighted density of both spins", largest_difference(weighted, sum), 1e-12);
    }
    if (!cuda) {
        const auto host = std::make_shared<const Functional>("pbe");
        report("electrostatics against differences of its energy",
               largest_difference(forces("pbe", "small", system.density).electrostatic, differences(system, 0.05, [&](const System& x) {
                   return grid_energies(x, host, "small", true).coulomb + attraction(x, "small");
               })), 3e-4); // the energy itself is rough on this scale: that is the grid's error
    }
    const vec<f64> electrostatic = forces("pbe", "medium", system.density).electrostatic;
    report("electrostatics, medium against fine grid", largest_difference(electrostatic, forces("pbe", "fine", system.density).electrostatic), 2e-6);
    f64 net = 0.0;
    for (usize d = 0; d < 3; ++d) net = std::max(net, std::abs(electrostatic[d] + electrostatic[3 + d] + electrostatic[6 + d]));
    report("electrostatics, sum over the atoms", net, 2e-6);

    // Gaussians instead, against PySCF's analytic derivatives (make_reference.py)
    const InputFile file{argv[2]};
    const Molecule  water = file.molecule();
    const Basis     gaussians = make_gaussian_basis(water, file.integers("gaussian/atom"), file.integers("gaussian/powers"),
                                                    file.integers("gaussian/primitive"), file.doubles("gaussian/exponent"),
                                                    file.doubles("gaussian/weight"));
    ForceSetup      setup{water, gaussians, make_grid(water, "medium"), cutoff_radii(gaussians, 1e-13)};
    const GridGradient got_open = grid_gradient(setup, "pbe", file.doubles("open_shell/density"), cuda);
    report("pbe against PySCF, open shell", largest_difference(got_open.functional, file.doubles("open_shell/gradient/pbe")), 3e-6);
    const GridGradient got = grid_gradient(std::move(setup), "pbe", file.doubles("density"), cuda);
    report("electrostatics against PySCF's integrals", largest_difference(got.electrostatic, file.doubles("gradient/electrostatic")), 3e-6);
    {
        const auto grid = std::make_shared<const Grid>(build_grid(water, exchange_shape(grid_preset("medium"))));
        for (const auto& [name, x] : {std::pair{"gradient/exchange", Interaction{1.0, 0.0, 0.0}}, std::pair{"gradient/exchange_long", Interaction{0.0, 1.0, 0.3}}}) {
            const ExchangeGradient k = exchange_gradient({water, gaussians, grid, cutoff_radii(gaussians, 1e-13)}, x, file.doubles("density"), cuda);
            report(std::string{name} + " against PySCF's integrals", largest_difference(k.gradient, file.doubles(name)), 3e-6);
            report("its energy", std::abs(k.energy - file.attribute(name, "energy")), 3e-6);
        }
    }
    report("pbe against PySCF", largest_difference(got.functional, file.doubles("gradient/pbe")), 3e-6);
    return failures == 0 ? 0 : 1;
}

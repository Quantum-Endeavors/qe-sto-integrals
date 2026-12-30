/*
 * The scalar X2C Hamiltonian and its part of the forces, against closed forms and differences of the energy.
 *
 *   test_x2c host|cuda
 */

#include "../../core-matrices/tests/host_builder.hpp"
#include "sto_dft/forces.hpp"
#include "sto_dft/starting_density.hpp"
#include "sto_dft/x2c.hpp"
#include "test_backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

using namespace sto_dft;

namespace {

    constexpr f64 kLight = 137.03599967994;

    int failures = 0;

    void report(const std::string& what, f64 error, f64 allowed) {
        std::printf("%s %-62s %.2e (allowed %.0e)\n", error <= allowed ? "ok  " : "FAIL", what.c_str(), error, allowed);
        failures += error <= allowed ? 0 : 1;
    }

    struct Shell {
        int atom, n, l;
        f64 zeta;
    };

    /** Made-up functions: the core of a heavy atom, and enough around it to polarize. */
    struct System {
        Molecule molecule;
        vec<i32> atom, quantum;
        vec<f64> zeta;

        System(Molecule m, const vec<Shell>& shells) : molecule(std::move(m)) {
            for (const Shell& s : shells)
                for (int k = -s.l; k <= s.l; ++k) {
                    atom.push_back(s.atom);
                    quantum.insert(quantum.end(), {s.n, s.l, k});
                    zeta.push_back(s.zeta);
                }
        }

        [[nodiscard]] usize size() const { return atom.size(); }
        [[nodiscard]] Basis basis() const { return make_slater_basis(molecule, atom, quantum, zeta); }

        [[nodiscard]] X2cMatrices matrices() const {
            sto_core::PlanData plan;
            for (int a = 0; a < molecule.atoms(); ++a) plan.center_ids.push_back(a);
            plan.center_elements    = molecule.elements;
            plan.center_coordinates = molecule.coordinates;
            for (usize i = 0; i < size(); ++i) {
                plan.orbital_center_rows.push_back(atom[i]);
                plan.orbital_n.push_back(quantum[3 * i]);
                plan.orbital_l.push_back(quantum[3 * i + 1]);
                plan.orbital_m.push_back(quantum[3 * i + 2]);
                plan.orbital_alphas.push_back(zeta[i]);
                plan.orbital_norms.push_back(std::pow(2.0 * zeta[i], quantum[3 * i] + 0.5) / std::sqrt(std::tgamma(2.0 * quantum[3 * i] + 1.0)));
            }
            sto_core::CoreMatrixOptions options;
            options.x2c            = true;
            options.angular_points = 1202;
            sto_core::CoreMatrices m = sto_core::build_host(plan, options);
            return {std::move(m.S), std::move(m.T), std::move(m.V_ne), std::move(m.W), kLight};
        }
    };

    f64 trace(const vec<f64>& a, const vec<f64>& b) {
        f64 sum = 0.0;
        for (usize i = 0; i < a.size(); ++i) sum += a[i] * b[i];
        return sum;
    }

    /** C C^T of a few orbitals without any symmetry, orthonormal only on their own atom's scale. */
    vec<f64> some_density(const System& system) {
        const usize n = system.size();
        vec<f64>    density(n * n, 0.0);
        for (usize orbital = 0; orbital < n / 2; ++orbital) {
            vec<f64> c(n);
            for (usize i = 0; i < n; ++i) c[i] = (i == 2 * orbital ? 0.8 : 0.0) + 0.05 * std::sin(1.0 + 3.7 * static_cast<f64>(i * orbital + i));
            for (usize i = 0; i < n; ++i)
                for (usize j = 0; j < n; ++j) density[i * n + j] += 2.0 * c[i] * c[j];
        }
        return density;
    }

    void one_function() {
        // a 1s function: S = 1, T = zeta^2 / 2, V = -Z zeta, W = -Z zeta^3, and the electronic solution of a 2 x 2 problem
        const f64  z = 80.0, zeta = 91.0, c2 = kLight * kLight;
        const f64  t = 0.5 * zeta * zeta, v = -z * zeta, w = -z * zeta * zeta * zeta;
        const f64  small = w / (2.0 * t) - 2.0 * c2, mixed = 2.0 * c2 * t;
        const f64  expected = 0.5 * (v + small) + std::sqrt(0.25 * (v - small) * (v - small) + mixed);
        const auto h        = x2c_hamiltonian({{1.0}, {t}, {v}, {w}, kLight});
        report("one function against its closed form (relative)", std::abs(h[0] / expected - 1.0), 1e-13);
        const System atom{{{80}, {0.0, 0.0, 0.0}}, {{0, 1, 0, zeta}}};
        // two electrons in one function, whatever the Hamiltonian; more would not fit
        const auto   d = starting_density({{2}, {0.0, 0.0, 0.0}}, atom.basis(), vec<f64>{1.0}, vec<f64>{t}, kLight);
        report("starting density of one function", std::abs(d[0] - 2.0), 1e-12);
    }

    /** An open d shell keeps its electrons, spread evenly; the lowest orbitals would hold another number of them. */
    void iron() {
        const System atom{{{26}, {0.0, 0.0, 0.0}}, {{0, 1, 0, 25.4}, {0, 2, 0, 9.6}, {0, 3, 0, 4.3}, {0, 4, 0, 1.6}, {0, 4, 0, 0.9}, {0, 2, 1, 10.9},
                                                    {0, 3, 1, 4.0}, {0, 3, 2, 5.6}, {0, 3, 2, 2.0}}};
        const usize       n = atom.size();
        const X2cMatrices m = atom.matrices();
        const vec<f64>    d = starting_density(atom.molecule, atom.basis(), m.overlap, m.kinetic, kLight);
        f64               electrons = 0.0, worst = 0.0;
        for (int k = -2; k <= 2; ++k) {
            f64 of_m = 0.0;
            for (usize i = 0; i < n; ++i)
                for (usize j = 0; j < n; ++j)
                    if (atom.quantum[3 * i + 1] == 2 && atom.quantum[3 * i + 2] == k) of_m += d[i * n + j] * m.overlap[j * n + i];
            worst = std::max(worst, std::abs(of_m - 6.0 / 5.0));
        }
        electrons = trace(d, m.overlap);
        report("starting density of iron, all electrons", std::abs(electrons - 26.0), 1e-10);
        report("starting density of iron, its d electrons", worst, 1e-10);
    }

    void light_limit(const X2cMatrices& m, const vec<f64>& density) {
        X2cMatrices slow = m;
        slow.speed_of_light *= 1e3;
        const vec<f64> h = x2c_hamiltonian(slow);
        const usize    n = static_cast<usize>(std::lround(std::sqrt(static_cast<f64>(h.size()))));
        f64            worst = 0.0;
        for (usize i = 0; i < h.size(); ++i) worst = std::max(worst, std::abs(h[i] - m.kinetic[i] - m.attraction[i]) / std::sqrt(m.kinetic[i / n * (n + 1)] * m.kinetic[i % n * (n + 1)]));
        report("T + V when light is 10^3 times as fast (relative)", worst, 2e-4);
        const X2cDensities p = x2c_densities(slow, density);
        worst                = 0.0;
        for (usize i = 0; i < h.size(); ++i) worst = std::max({worst, std::abs(p.attraction[i] - density[i]), std::abs(p.kinetic[i] - density[i])});
        report("the density matrix for T and V, likewise", worst, 1e-5);
    }

    /** Each of the four against differences of tr(D H_x2c), along a change that respects the matrices' scales. */
    void densities_against_differences(const X2cMatrices& m, const vec<f64>& density) {
        const X2cDensities p = x2c_densities(m, density);
        const usize        n = static_cast<usize>(std::lround(std::sqrt(static_cast<f64>(density.size()))));
        const std::tuple<const char*, vec<f64> X2cMatrices::*, const vec<f64>*> cases[] = {{"S", &X2cMatrices::overlap, &p.overlap},
                                                                                          {"T", &X2cMatrices::kinetic, &p.kinetic},
                                                                                          {"V", &X2cMatrices::attraction, &p.attraction},
                                                                                          {"W", &X2cMatrices::w, &p.w}};
        for (const auto& [name, member, by_matrix] : cases) {
            const vec<f64>& a = m.*member;
            vec<f64>        change(a.size());
            for (usize i = 0; i < n; ++i)
                for (usize j = 0; j < n; ++j)
                    change[i * n + j] = std::cos(1.0 + static_cast<f64>(i + j) + static_cast<f64>(i * j)) * std::sqrt(std::abs(a[i * (n + 1)] * a[j * (n + 1)]));
            const auto energy = [&](f64 by) {
                X2cMatrices moved = m;
                for (usize i = 0; i < a.size(); ++i) (moved.*member)[i] += by * change[i];
                return trace(density, x2c_hamiltonian(moved));
            };
            const f64 h = 1e-4, want = (8.0 * (energy(h) - energy(-h)) - (energy(2.0 * h) - energy(-2.0 * h))) / (12.0 * h);
            report(std::string{"derivative with respect to "} + name + " (relative)", std::abs(trace(*by_matrix, change) / want - 1.0), 1e-7);
        }
    }

    vec<f64> gradient(const System& system, const vec<f64>& density, const char* preset, [[maybe_unused]] bool cuda) {
        const X2cDensities p     = x2c_densities(system.matrices(), density);
        const Basis        basis = system.basis();
        ForceSetup setup{system.molecule, basis, std::make_shared<const Grid>(build_grid(system.molecule, grid_preset(preset))), cutoff_radii(basis, 1e-13)};
        const auto pbe = std::make_shared<const Functional>("pbe", cuda);
#ifdef STO_DFT_HAVE_CUDA
        const auto forces = cuda ? make_cuda_grid_forces(std::move(setup), pbe) : make_host_grid_forces(std::move(setup), pbe);
#else
        const auto forces = make_host_grid_forces(std::move(setup), pbe);
#endif
        vec<f64> weighted = p.overlap;
        for (f64& x : weighted) x = -x;
        vec<f64>       out      = overlap_kinetic_gradient(system.molecule, basis, p.kinetic, weighted);
        const vec<f64> operators = forces->nuclear_operators(p.attraction, p.w);
        for (usize i = 0; i < out.size(); ++i) out[i] += operators[i];
        return out;
    }

    f64 largest_difference(const vec<f64>& a, const vec<f64>& b) {
        f64 worst = 0.0;
        for (usize i = 0; i < a.size(); ++i) worst = std::max(worst, std::abs(a[i] - b[i]));
        return worst;
    }

} // namespace

int main(int argc, char** argv) {
    BuilderOptions options;
    if (argc != 2) return 2;
    if (!select_backend(argv[1], options)) return 77;
    const bool cuda = options.backend == Backend::cuda;

    const System   system{{{53, 1, 8}, {0.1, 0.0, -0.1, 1.4, 1.9, 1.3, -2.0, 0.4, 2.6}},
                          {{0, 1, 0, 52.5}, {0, 2, 0, 24.0}, {0, 2, 1, 24.5}, {0, 3, 2, 14.0}, {0, 5, 0, 2.6}, {0, 5, 1, 2.2},
                           {1, 1, 0, 1.2}, {2, 1, 0, 7.6}, {2, 2, 1, 2.2}}};
    const vec<f64> density = some_density(system);
    const vec<f64> medium  = gradient(system, density, "medium", cuda);
    if (!cuda) {
        const X2cMatrices m = system.matrices();
        one_function();
        iron();
        light_limit(m, density);
        densities_against_differences(m, density);
        // moving the third atom is moving the other two the other way
        const f64 h = 0.02;
        vec<f64>  energy(6 * 4), want(9, 0.0);
#pragma omp parallel for schedule(dynamic)
        for (usize k = 0; k < energy.size(); ++k) {
            System moved = system;
            moved.molecule.coordinates[k / 4] += h * std::array{1.0, -1.0, 2.0, -2.0}[k % 4];
            energy[k] = trace(density, x2c_hamiltonian(moved.matrices()));
        }
        for (usize c = 0; c < 6; ++c) {
            want[c] = (8.0 * (energy[4 * c] - energy[4 * c + 1]) - (energy[4 * c + 2] - energy[4 * c + 3])) / (12.0 * h);
            want[6 + c % 3] -= want[c];
        }
        report("one-electron gradient against differences, medium grid", largest_difference(medium, want), 1e-5);
        report("one-electron gradient against differences, fine grid", largest_difference(gradient(system, density, "fine", cuda), want), 2e-6);
    } else {
        report("one-electron gradient, GPU against host", largest_difference(medium, gradient(system, density, "medium", false)), 1e-8);
    }
    return failures == 0 ? 0 : 1;
}

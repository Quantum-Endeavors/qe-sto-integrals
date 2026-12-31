/*
 * Slater functions s to g on the grid: the grid's overlap and kinetic-energy matrices (which use every value
 * and gradient) against the closed forms, and the starting density against properties a superposition of
 * free atoms must have.
 *
 *   test_slater_grid host|cuda
 */

#include "sto_core/same_center.hpp"
#include "sto_core/two_center.hpp"
#include "sto_dft/matrix_builder.hpp"
#include "sto_dft/starting_density.hpp"
#include "test_backend.hpp"

#include <cmath>
#include <cstdio>

using namespace sto_dft;

namespace {

    f64 radial_norm(int n, f64 zeta) { return std::pow(2.0 * zeta, n + 0.5) / std::sqrt(std::tgamma(2.0 * n + 1.0)); }

    struct Shell {
        int atom, n, l;
        f64 zeta;
    };

} // namespace

int main(int argc, char** argv) {
    BuilderOptions options;
    if (argc < 2) return 2;
    if (!select_backend(argv[1], options)) return 77;

    const Molecule molecule{{8, 1, 6}, {0.0, 0.1, 0.0, 1.3, 1.1, -0.4, -1.2, 0.5, 1.9}};
    // made-up exponents; n > l + 1 and an l = 4 shell included
    const Shell shells[] = {{0, 1, 0, 7.5}, {0, 2, 0, 2.3}, {0, 2, 1, 2.1}, {0, 3, 2, 1.9}, {0, 5, 4, 2.6}, {1, 1, 0, 1.2},
                            {1, 2, 1, 1.4}, {2, 1, 0, 5.6}, {2, 2, 0, 1.6}, {2, 2, 1, 1.5}, {2, 3, 1, 1.1}, {2, 4, 3, 2.2}};
    vec<i32> atom, quantum;
    vec<f64> zeta;
    for (const Shell& s : shells)
        for (int m = -s.l; m <= s.l; ++m) {
            atom.push_back(s.atom);
            quantum.insert(quantum.end(), {s.n, s.l, m});
            zeta.push_back(s.zeta);
        }
    const usize n = atom.size();
    vec<f64>    overlap(n * n), kinetic(n * n);
    for (usize i = 0; i < n; ++i)
        for (usize j = 0; j < n; ++j) {
            const i32 *a = &quantum[3 * i], *b = &quantum[3 * j];
            const f64  na = radial_norm(a[0], zeta[i]), nb = radial_norm(b[0], zeta[j]);
            f64&       s = overlap[i * n + j];
            f64&       t = kinetic[i * n + j];
            if (atom[i] == atom[j]) {
                s = sto_core::same_center_overlap(a[0], a[1], a[2], zeta[i], na, b[0], b[1], b[2], zeta[j], nb);
                t = sto_core::same_center_kinetic(a[0], a[1], a[2], zeta[i], na, b[0], b[1], b[2], zeta[j], nb);
            } else {
                sto_core::two_center_overlap_kinetic(a[0], a[1], a[2], zeta[i], na, &molecule.coordinates[3 * atom[i]], b[0],
                                                     b[1], b[2], zeta[j], nb, &molecule.coordinates[3 * atom[j]], s, t);
            }
        }
    const Basis basis    = make_slater_basis(molecule, atom, quantum, zeta);
    int         failures = 0;
    const auto  report   = [&](const char* what, f64 error, f64 allowed) {
        std::printf("%s %-34s %.2e (allowed %.0e)\n", error <= allowed ? "ok  " : "FAIL", what, error, allowed);
        failures += error <= allowed ? 0 : 1;
    };

    const auto  functional = std::make_shared<Functional>("pbe", options.backend == Backend::cuda);
    const auto  potential  = [&](const Molecule& molecule, const Basis& basis, const std::shared_ptr<const Functional>& functional, const char* preset) {
        GridSetup setup{basis, {}, {}, cutoff_radii(basis, 1e-12)};
#ifdef STO_DFT_HAVE_CUDA
        if (options.backend == Backend::cuda) {
            setup.semilocal = std::make_shared<const Grid>(build_grid(molecule, grid_preset(preset), becke_weights_cuda));
            return make_cuda_grid_potential(std::move(setup), functional);
        }
#endif
        setup.semilocal = std::make_shared<const Grid>(build_grid(molecule, grid_preset(preset)));
        return make_host_grid_potential(std::move(setup), functional);
    };
    const auto grid = potential(molecule, basis, functional, "medium");
    vec<f64>   s(n * n), t(n * n), v(n * n);
    grid->one_electron(s, t);
    f64 worst_s = 0.0, worst_t = 0.0;
    for (usize i = 0; i < s.size(); ++i) {
        worst_s = std::max(worst_s, std::abs(s[i] - overlap[i]));
        worst_t = std::max(worst_t, std::abs(t[i] - kinetic[i]));
    }
    report("grid overlap against closed form", worst_s, 5e-8);
    report("grid kinetic against closed form", worst_t, 1e-6);

    const vec<f64> density = starting_density(molecule, basis, overlap, kinetic);
    f64            trace = 0.0, asymmetry = 0.0, m_spread = 0.0;
    for (usize i = 0; i < n; ++i)
        for (usize j = 0; j < n; ++j) {
            trace += density[i * n + j] * overlap[i * n + j];
            asymmetry = std::max(asymmetry, std::abs(density[i * n + j] - density[j * n + i]));
        }
    for (usize i = 0; i + 1 < n; ++i) // spherical: the same occupation for every m of a shell
        if (quantum[3 * i + 2] < quantum[3 * i + 1]) m_spread = std::max(m_spread, std::abs(density[i * n + i] - density[(i + 1) * n + i + 1]));
    report("electrons of the starting density", std::abs(trace - 15.0), 1e-10);
    report("symmetry of the starting density", asymmetry, 1e-14);
    report("its atoms are spherical", m_spread, 1e-10);
    report("its electrons on the grid", std::abs(grid->build(density, v).electrons - 15.0), 1e-4);

    // Helium in two 1s functions: the expected density minimizes the exact energy expression
    // (30-digit arithmetic; E = -2.8616725978 Eh, the Roothaan-Hartree-Fock value of this basis)
    const Molecule helium{{2}, {0.0, 0.0, 0.0}};
    const f64      z[2] = {1.45363, 2.91093}, c[2] = {0.843784724528873101, 0.180687168475273869};
    vec<f64>       hs(4), ht(4);
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
            hs[2 * i + j] = sto_core::same_center_overlap(1, 0, 0, z[i], radial_norm(1, z[i]), 1, 0, 0, z[j], radial_norm(1, z[j]));
            ht[2 * i + j] = sto_core::same_center_kinetic(1, 0, 0, z[i], radial_norm(1, z[i]), 1, 0, 0, z[j], radial_norm(1, z[j]));
        }
    const vec<f64> he = starting_density(helium, make_slater_basis(helium, {0, 0}, {1, 0, 0, 1, 0, 0}, {z[0], z[1]}), hs, ht);
    f64            worst = 0.0;
    for (int i = 0; i < 4; ++i) worst = std::max(worst, std::abs(he[i] - 2.0 * c[i / 2] * c[i % 2]));
    report("helium's Hartree-Fock density", worst, 1e-7);

    // r2SCAN on krypton: `medium` has too few shells for a heavy atom, `heavy` has enough
    const Molecule krypton{{36}, {0.0, 0.0, 0.0}};
    const Shell    kr[] = {{0, 1, 0, 36.7}, {0, 1, 0, 180.0}, {0, 2, 0, 19.7}, {0, 2, 0, 11.4}, {0, 2, 1, 19.7}, {0, 2, 1, 11.4}, {0, 3, 0, 10.2},
                           {0, 3, 0, 5.9}, {0, 3, 1, 10.2}, {0, 3, 1, 5.9}, {0, 3, 2, 6.7}, {0, 3, 2, 3.9}, {0, 4, 0, 2.7}, {0, 4, 0, 1.55}, {0, 4, 1, 2.7}, {0, 4, 1, 1.55}};
    vec<i32> q;
    vec<f64> kr_zeta;
    for (const Shell& shell : kr)
        for (int m = -shell.l; m <= shell.l; ++m) {
            q.insert(q.end(), {shell.n, shell.l, m});
            kr_zeta.push_back(shell.zeta);
        }
    const usize k = kr_zeta.size();
    vec<f64>    ks(k * k), kt(k * k);
    for (usize i = 0; i < k; ++i)
        for (usize j = 0; j < k; ++j) {
            const i32 *a = &q[3 * i], *b = &q[3 * j];
            const f64  na = radial_norm(a[0], kr_zeta[i]), nb = radial_norm(b[0], kr_zeta[j]);
            ks[k * i + j] = sto_core::same_center_overlap(a[0], a[1], a[2], kr_zeta[i], na, b[0], b[1], b[2], kr_zeta[j], nb);
            kt[k * i + j] = sto_core::same_center_kinetic(a[0], a[1], a[2], kr_zeta[i], na, b[0], b[1], b[2], kr_zeta[j], nb);
        }
    const Basis    kr_basis   = make_slater_basis(krypton, vec<i32>(k, 0), q, kr_zeta);
    const vec<f64> kr_density = starting_density(krypton, kr_basis, ks, kt);
    const auto     r2scan     = std::make_shared<Functional>("r2scan", options.backend == Backend::cuda);
    const auto     energy     = [&](const char* preset) {
        vec<f64> matrix(k * k);
        return potential(krypton, kr_basis, r2scan, preset)->build(kr_density, matrix).semilocal;
    };
    const f64 converged = energy("ultrafine"), missed = std::abs(energy("medium") - converged);
    report("krypton, r2SCAN, heavy grid", std::abs(energy("heavy") - converged), 1e-6);
    std::printf("     (the medium grid is off by %.1e)\n", missed);
    failures += missed > 1e-4 ? 0 : 1; // else this test shows nothing
    return failures == 0 ? 0 : 1;
}

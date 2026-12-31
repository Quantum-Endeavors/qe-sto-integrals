/*
 * All five functionals against PySCF, for a closed and an open shell: same Gaussian basis, same grid points,
 * same integrals, same density. What is compared is therefore the whole arithmetic (basis values, density, tau, Libxc's inputs and
 * scaling, VV10, matrix assembly, J and K from the packed integrals), not grid convergence.
 *
 *   test_gaussian_reference <reference.h5> host|cuda [stream]
 *
 * `stream` keeps only a fraction of the integrals on the device.
 */

#include "sto_dft/files.hpp"
#include "sto_dft/matrix_builder.hpp"
#include "test_backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <span>
#include <string>

using namespace sto_dft;

namespace {

    f64 largest_difference(std::span<const f64> a, std::span<const f64> b) {
        f64 worst = a.size() == b.size() ? 0.0 : INFINITY;
        for (usize i = 0; i < std::min(a.size(), b.size()); ++i) worst = std::max(worst, std::abs(a[i] - b[i]));
        return worst;
    }

    bool close(const std::string& what, f64 matrix, f64 coulomb, f64 exchange, f64 electrons) {
        const bool ok = matrix < 1e-11 && std::abs(coulomb) < 1e-11 && std::abs(exchange) < 1e-11 && std::abs(electrons) < 1e-11;
        std::printf("%s %-22s max|dV| %.1e  dE_J %.1e  dE_xc %.1e  dN %.1e\n", ok ? "ok  " : "FAIL", what.c_str(), matrix,
                    std::abs(coulomb), std::abs(exchange), std::abs(electrons));
        return ok;
    }

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    BuilderOptions options;
    if (!select_backend(argv[2], options)) return 77;
    options.cutoff    = 1e-16;
    const bool stream = argc > 3 && std::string{argv[3]} == "stream";

    const InputFile file{argv[1]};
    const Molecule  molecule = file.molecule();
    int             failures = 0;
    const auto      builder  = [&](const std::string& name, int spins) {
        MatrixInput input;
        input.basis = make_gaussian_basis(molecule, file.integers("gaussian/atom"), file.integers("gaussian/powers"),
                                          file.integers("gaussian/primitive"), file.doubles("gaussian/exponent"),
                                          file.doubles("gaussian/weight"));
        const usize n       = static_cast<usize>(input.basis.size());
        input.grid          = {file.doubles("grid/points"), file.doubles("grid/weights")};
        input.nonlocal_grid = {file.doubles("nonlocal_grid/points"), file.doubles("nonlocal_grid/weights")};
        sort_spatially(input.grid);
        sort_spatially(input.nonlocal_grid);
        input.eri      = file.eri("eri", n);
        input.eri_long = file.eri("eri_lr", n);
        if (stream) options.eri_bytes = input.eri.size() * sizeof(f64) / 3;
        MatrixBuilder made(std::move(input), name, options, spins);
        if (stream && made.resident_integrals() >= pair_index(pair_index(n, 0), 0)) {
            std::printf("FAIL %s: nothing was streamed\n", name.c_str());
            ++failures;
        }
        return made;
    };
    const auto check = [&](const std::string& what, const std::string& expected, const Potential& got) {
        const auto energy = [&](const char* key) { return file.attribute(expected + "/veff", key); };
        failures += close(what, largest_difference(file.doubles(expected + "/veff"), got.effective), got.coulomb - energy("coulomb"),
                          got.exchange_correlation - energy("exchange_correlation"), got.grid_electrons - energy("grid_electrons")) ? 0 : 1;
    };
    for (const auto functional : functional_names()) {
        const std::string name{functional};
        const vec<f64>    density = file.doubles("density");
        const Potential   closed  = builder(name, 1).build(density);
        check(name, "expected/" + name, closed);

        MatrixBuilder polarized = builder(name, 2);
        check(name + ", open shell", "open_shell/expected/" + name, polarized.build(file.doubles("open_shell/density")));

        vec<f64> halves; // a closed shell treated as an open one is still the same molecule
        for (usize i = 0; i < 2 * density.size(); ++i) halves.push_back(0.5 * density[i % density.size()]);
        const Potential same = polarized.build(halves);
        vec<f64>        twice = closed.effective;
        twice.insert(twice.end(), closed.effective.begin(), closed.effective.end());
        failures += close(name + ", equal spins", largest_difference(twice, same.effective), same.coulomb - closed.coulomb,
                          same.exchange_correlation - closed.exchange_correlation, same.grid_electrons - closed.grid_electrons) ? 0 : 1;
    }
    return failures == 0 ? 0 : 1;
}

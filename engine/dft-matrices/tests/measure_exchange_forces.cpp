/*
 * How the forces of exact exchange depend on their grid: the choice of exchange_shape() rests on it.
 *
 *   measure_exchange_forces host|cuda <result.h5> <density.h5> [omega]
 *
 * Any density matrix will do. The last grid is the reference; the largest difference of a component of the
 * gradient and that of the energy are for the whole of exact exchange, or for erf(omega r)/r if omega is given.
 */

#include "sto_dft/exchange_forces.hpp"
#include "sto_dft/files.hpp"
#include "test_backend.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <utility>

using namespace sto_dft;

int main(int argc, char** argv) {
    BuilderOptions options;
    if (argc < 4) return 2;
    if (!select_backend(argv[1], options)) return 77;
    const InputFile   file{argv[2]};
    const Molecule    molecule = file.molecule();
    const Basis       basis    = file.slater_basis();
    const vec<f64>    density  = InputFile{argv[3]}.doubles("density");
    const Interaction interaction = argc > 4 ? Interaction{0.0, 1.0, std::atof(argv[4])} : Interaction{};

    constexpr std::pair<int, int> kShapes[] = {{30, 194}, {40, 302}, {50, 194}, {50, 302}, {50, 434}, {75, 302}, {75, 434}, {75, 590}, {100, 434}, {100, 770}, {125, 974}};
    vec<ExchangeGradient> found;
    vec<f64>              seconds;
    vec<usize>            points;
    for (const auto& [radial, angular] : kShapes) {
        const auto start = std::chrono::steady_clock::now();
        const auto run   = [&] {
            const GridShape shape{.radial = radial, .angular = angular};
#ifdef STO_DFT_HAVE_CUDA
            if (options.backend == Backend::cuda) {
                auto grid = std::make_shared<const Grid>(build_grid(molecule, shape, becke_weights_cuda));
                points.push_back(grid->size());
                return make_cuda_exchange_forces({molecule, basis, std::move(grid), cutoff_radii(basis, options.cutoff)}, interaction)->build(density);
            }
#endif
            auto grid = std::make_shared<const Grid>(build_grid(molecule, shape));
            points.push_back(grid->size());
            return make_host_exchange_forces({molecule, basis, std::move(grid), cutoff_radii(basis, options.cutoff)}, interaction)->build(density);
        };
        found.push_back(run());
        seconds.push_back(std::chrono::duration<f64>(std::chrono::steady_clock::now() - start).count());
    }
    const ExchangeGradient& best = found.back();
    std::printf("%d atoms, %d functions\n", molecule.atoms(), basis.size());
    for (usize i = 0; i < found.size(); ++i) {
        f64 worst = 0.0, net[3] = {};
        for (usize c = 0; c < best.gradient.size(); ++c) {
            worst = std::max(worst, std::abs(found[i].gradient[c] - best.gradient[c]));
            net[c % 3] += found[i].gradient[c];
        }
        std::printf("%3d x %4d  points %8zu  energy %+.1e Eh  force %.1e Eh/bohr  net force %.1e  %.2f s\n", kShapes[i].first, kShapes[i].second,
                    points[i], found[i].energy - best.energy, worst, std::max({std::abs(net[0]), std::abs(net[1]), std::abs(net[2])}), seconds[i]);
    }
    return 0;
}

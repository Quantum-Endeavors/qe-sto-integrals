#pragma once

// The core matrices on the host, slowly: a reference for tests, here and in dft-matrices.

#include <algorithm>
#include <array>
#include <utility>
#include <vector>

#include "sto_core/angular.hpp"
#include "sto_core/builder_internal.hpp"
#include "sto_core/grid_math.hpp"
#include "sto_core/quadrature.hpp"

namespace sto_core {

// What gpu_builder_cuda.cu does, one point at a time.
inline CoreMatrices build_host(const PlanData& data, const CoreMatrixOptions& options) {
    const int n = data.n_orbitals(), atoms = data.n_centers();
    const AngularRule angular = lebedev_rule(options.angular_points);
    const std::vector<double> separations = center_separations(data);
    const std::vector<ShellBound> shells = shell_bounds(data);
    const std::vector<OrbitalParams> orbitals = orbital_params(data);
    const GridInput grid{data.center_coordinates.data(), data.center_elements.data(), separations.data(), atoms,
                         shells.data(), static_cast<int>(shells.size()), options.point_tolerance, options.x2c};
    // Summed per radial shell first: a million terms added one by one lose three digits.
    GridSums sums, shell;
    const auto each = [](GridSums& s) { return std::array{&s.S, &s.V, &s.D[0], &s.D[1], &s.D[2], &s.VL}; };
    for (GridSums* s : {&sums, &shell}) {
        for (std::vector<double>* m : each(*s)) m->assign(static_cast<std::size_t>(n) * n, 0.0);
    }
    std::vector<double> distance(atoms), phi(n), laplacian(n);
    for (int home = 0; home < atoms; ++home) {
        const RadialGrid radial = atom_radial_grid(data, home, options);
        for (std::size_t a = 0; a < radial.nodes.size(); ++a) {
            const double r = radial.nodes[a];
            for (std::size_t g = 0; g < angular.size(); ++g) {
                GridPoint p;
                if (!grid_point(grid, home, r, &angular.points[3 * g], radial.weights[a] * r * r * angular.weights[g], distance.data(), 1, p)) continue;
                for (int i = 0; i < n; ++i) {
                    phi[i] = orbital_value(orbitals[i], p.x, p.y, p.z);
                    laplacian[i] = orbital_laplacian(orbitals[i], phi[i], p.x, p.y, p.z);
                }
                for (int i = 0; i < n; ++i) {
                    for (int j = 0; j < n; ++j) {
                        const std::size_t at = static_cast<std::size_t>(i) * n + j;
                        const double product = phi[i] * phi[j];
                        shell.S[at] += p.w * product;
                        shell.V[at] += p.wv * product;
                        shell.D[0][at] += p.w * p.x * product;
                        shell.D[1][at] += p.w * p.y * product;
                        shell.D[2][at] += p.w * p.z * product;
                        shell.VL[at] += p.wv * phi[i] * laplacian[j];
                    }
                }
            }
            for (int k = 0; k < 6; ++k) {
                std::vector<double>& total_k = *each(sums)[k];
                std::vector<double>& shell_k = *each(shell)[k];
                for (std::size_t at = 0; at < total_k.size(); ++at) total_k[at] += std::exchange(shell_k[at], 0.0);
            }
        }
    }
    return finish_core_matrices(sums, data, options);
}

} // namespace sto_core

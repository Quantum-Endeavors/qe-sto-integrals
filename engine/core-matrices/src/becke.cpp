#include "sto_core/becke.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#ifdef STO_CORE_HAVE_OPENMP
#include <omp.h>
#endif

namespace sto_core {

BeckeContext build_becke_context(const std::vector<double>& center_coordinates, int n_centers) {
    BeckeContext ctx;
    ctx.n_centers = n_centers;
    ctx.center_coordinates = center_coordinates;
    ctx.separations.assign(static_cast<size_t>(n_centers) * n_centers, 0.0);

    for (int i = 0; i < n_centers; ++i) {
        for (int j = 0; j < n_centers; ++j) {
            if (i == j) continue;
            double dx = center_coordinates[3 * i + 0] - center_coordinates[3 * j + 0];
            double dy = center_coordinates[3 * i + 1] - center_coordinates[3 * j + 1];
            double dz = center_coordinates[3 * i + 2] - center_coordinates[3 * j + 2];
            double sep = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (sep == 0.0) {
                throw std::invalid_argument(
                    "distinct centers occupy the same coordinates; the Becke partition is undefined"
                );
            }
            ctx.separations[static_cast<size_t>(i) * n_centers + j] = sep;
        }
    }
    return ctx;
}

void becke_weight_for_center(
    const BeckeContext& ctx,
    const std::vector<double>& points,
    int n_points,
    int home_center,
    int iterations,
    std::vector<double>& out_weight
) {
    out_weight.assign(n_points, 0.0);
    int n_centers = ctx.n_centers;

    if (n_centers == 1) {
        std::fill(out_weight.begin(), out_weight.end(), 1.0);
        return;
    }

    // O(n_points * n_centers^2) -- negligible for a handful of atoms, but
    // grows fast: at n_centers=33 (decanol) this single-threaded loop turned
    // out to dominate the *entire* wall time (a 33-atom, N=77 run took 228s
    // with the GPU sitting at 0% utilization almost throughout -- the CUDA
    // accumulation kernel was never the bottleneck, this was). r/cell must
    // be thread-private (each point needs its own), not shared like the
    // original serial version -- declared inside the parallel region below.
#ifdef STO_CORE_HAVE_OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int p = 0; p < n_points; ++p) {
        std::vector<double> r(n_centers);
        std::vector<double> cell(n_centers); // unnormalized P_i(point)

        double px = points[3 * p + 0];
        double py = points[3 * p + 1];
        double pz = points[3 * p + 2];

        for (int i = 0; i < n_centers; ++i) {
            double dx = px - ctx.center_coordinates[3 * i + 0];
            double dy = py - ctx.center_coordinates[3 * i + 1];
            double dz = pz - ctx.center_coordinates[3 * i + 2];
            r[i] = std::sqrt(dx * dx + dy * dy + dz * dz);
        }

        for (int i = 0; i < n_centers; ++i) {
            double product = 1.0;
            for (int j = 0; j < n_centers; ++j) {
                if (i == j) continue;
                double sep = ctx.separations[static_cast<size_t>(i) * n_centers + j];
                double mu = (r[i] - r[j]) / sep;
                mu = std::max(-1.0, std::min(1.0, mu));
                for (int it = 0; it < iterations; ++it) {
                    mu = 0.5 * (3.0 * mu - mu * mu * mu);
                }
                product *= 0.5 * (1.0 - mu);
            }
            cell[i] = product;
        }

        double total = 0.0;
        for (int i = 0; i < n_centers; ++i) total += cell[i];
        out_weight[p] = cell[home_center] / total;
    }
}

} // namespace sto_core

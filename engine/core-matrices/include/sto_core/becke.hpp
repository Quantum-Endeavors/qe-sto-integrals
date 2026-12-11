#pragma once

#include <vector>

namespace sto_core {

// Precomputed center-center separations, reused across every atom's grid
// batch (avoids recomputing the O(n_centers^2) pairwise distances per batch).
struct BeckeContext {
    int n_centers = 0;
    std::vector<double> center_coordinates; // (n_centers, 3), flattened
    std::vector<double> separations;        // (n_centers, n_centers), flattened
};

BeckeContext build_becke_context(const std::vector<double>& center_coordinates, int n_centers);

// Normalized Becke weight of `home_center` at every point in `points`
// (flattened (n_points, 3)). Mirrors becke.py's N-center fuzzy-Voronoi
// partition, generalized from the sibling package's two-center switch.
void becke_weight_for_center(
    const BeckeContext& ctx,
    const std::vector<double>& points,
    int n_points,
    int home_center,
    int iterations,
    std::vector<double>& out_weight
);

} // namespace sto_core

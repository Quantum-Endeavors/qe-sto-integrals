#pragma once

#include <vector>

namespace sto_core {

// One atom's 3D quadrature grid, in molecular (not atom-local) coordinates --
// mirrors quadrature.py's AtomicGrid.
struct AtomicGrid {
    std::vector<double> points;  // (n_points, 3), flattened
    std::vector<double> weights; // (n_points,), volume-element weight r^2 dr dOmega

    int n_points() const { return static_cast<int>(weights.size()); }
};

// The two factors of every atomic grid (build_atomic_grid's point (a, g) is
// center + r_nodes[a] * directions[g], weight r_weights[a] * r^2 * omega[g]).
// Exposed so the CUDA builder can form the points on the device instead of
// uploading every atom's full point list.
//
// radial_grid: n_panels equal Gauss-Legendre panels on [0, r_max], the first one
// halved towards the nucleus until it resolves a function of exponent alpha_max.
// Equal panels alone put a tight 1s inside a few nodes when a diffuse function sets r_max.
// alpha_max is the molecule's largest exponent, so the grid stays the same for every atom.
void radial_grid(
    double r_max, int n_panels, int order, double alpha_max, std::vector<double>& nodes, std::vector<double>& weights
);
void angular_grid(int n_u, int n_phi, std::vector<double>& directions, std::vector<double>& weights);

AtomicGrid build_atomic_grid(
    double center_x, double center_y, double center_z,
    double r_max, double alpha_max,
    int radial_panels, int radial_order,
    int angular_n_u, int angular_n_phi
);

} // namespace sto_core

#include "sto_core/quadrature.hpp"

#include <cmath>
#include <numbers>

#include "sto_core/gauss_legendre.hpp"

namespace sto_core {

// Panelled Gauss-Legendre nodes/weights on [0, r_max], uniform panel widths.
void radial_grid(double r_max, int n_panels, int order, std::vector<double>& nodes, std::vector<double>& weights) {
    auto [base_nodes, base_weights] = gauss_legendre(order);

    nodes.clear();
    weights.clear();
    nodes.reserve(static_cast<size_t>(n_panels) * order);
    weights.reserve(static_cast<size_t>(n_panels) * order);

    double panel_width = r_max / n_panels;
    for (int panel = 0; panel < n_panels; ++panel) {
        double left = panel * panel_width;
        double right = left + panel_width;
        double midpoint = 0.5 * (left + right);
        double half_width = 0.5 * (right - left);
        for (int k = 0; k < order; ++k) {
            nodes.push_back(midpoint + half_width * base_nodes[k]);
            weights.push_back(half_width * base_weights[k]);
        }
    }
}

// Unit directions and solid-angle weights (sum to 4*pi): Gauss-Legendre in
// u = cos(theta), uniform in phi. u-major ordering (matches quadrature.py).
void angular_grid(int n_u, int n_phi, std::vector<double>& directions, std::vector<double>& weights) {
    auto [u, w_u] = gauss_legendre(n_u);
    double dphi = 2.0 * std::numbers::pi / n_phi;

    directions.clear();
    weights.clear();
    directions.reserve(static_cast<size_t>(n_u) * n_phi * 3);
    weights.reserve(static_cast<size_t>(n_u) * n_phi);

    for (int i = 0; i < n_u; ++i) {
        double ui = u[i];
        double sin_theta = std::sqrt(std::max(0.0, 1.0 - ui * ui));
        for (int j = 0; j < n_phi; ++j) {
            double phi = dphi * j;
            directions.push_back(sin_theta * std::cos(phi));
            directions.push_back(sin_theta * std::sin(phi));
            directions.push_back(ui);
            weights.push_back(w_u[i] * dphi);
        }
    }
}

AtomicGrid build_atomic_grid(
    double center_x, double center_y, double center_z,
    double r_max,
    int radial_panels, int radial_order,
    int angular_n_u, int angular_n_phi
) {
    std::vector<double> r_nodes, r_weights;
    radial_grid(r_max, radial_panels, radial_order, r_nodes, r_weights);

    std::vector<double> directions, omega_weights;
    angular_grid(angular_n_u, angular_n_phi, directions, omega_weights);

    int n_r = static_cast<int>(r_nodes.size());
    int n_dir = static_cast<int>(omega_weights.size());

    AtomicGrid grid;
    grid.points.resize(static_cast<size_t>(n_r) * n_dir * 3);
    grid.weights.resize(static_cast<size_t>(n_r) * n_dir);

    for (int a = 0; a < n_r; ++a) {
        double r = r_nodes[a];
        double base_weight = r_weights[a] * r * r;
        for (int g = 0; g < n_dir; ++g) {
            size_t idx = static_cast<size_t>(a) * n_dir + g;
            grid.points[3 * idx + 0] = center_x + r * directions[3 * g + 0];
            grid.points[3 * idx + 1] = center_y + r * directions[3 * g + 1];
            grid.points[3 * idx + 2] = center_z + r * directions[3 * g + 2];
            grid.weights[idx] = base_weight * omega_weights[g];
        }
    }

    return grid;
}

} // namespace sto_core

#include "sto_core/quadrature.hpp"

#include <algorithm>
#include <cmath>

#include "sto_core/gauss_legendre.hpp"

namespace sto_core {

namespace {

constexpr double kCorePanel = 3.0;      // first panel, in units of 1 / (the atom's largest exponent)
constexpr double kNeighbourPanel = 0.25; // widest panel inside the molecule / nearest-neighbour distance
constexpr double kMargin = 4.0;         // bohr beyond the farthest atom that count as inside
constexpr double kTailGrowth = 1.5;
constexpr double kTailPanel = 4.0;      // bohr, widest panel in the tail

} // namespace

RadialGrid atom_radial_grid(const PlanData& data, int home, const CoreMatrixOptions& options) {
    const double* xyz = data.center_coordinates.data();
    double nearest = HUGE_VAL, farthest = 0.0;
    for (int c = 0; c < data.n_centers(); ++c) {
        if (c == home) continue;
        const double d = std::hypot(xyz[3 * c] - xyz[3 * home], xyz[3 * c + 1] - xyz[3 * home + 1], xyz[3 * c + 2] - xyz[3 * home + 2]);
        nearest = std::min(nearest, d);
        farthest = std::max(farthest, d);
    }
    double tightest = 0.0;
    for (int i = 0; i < data.n_orbitals(); ++i) {
        if (data.orbital_center_rows[i] == home) tightest = std::max(tightest, data.orbital_alphas[i]);
    }
    const double most_diffuse = *std::min_element(data.orbital_alphas.begin(), data.orbital_alphas.end());
    const double end = farthest + options.tail_exponent / most_diffuse;
    const double inside = std::min(options.panel_width, kNeighbourPanel * nearest);

    const auto [x, w] = gauss_legendre(options.radial_order);
    RadialGrid grid;
    double left = 0.0;
    double width = tightest > 0.0 ? std::min(inside, kCorePanel / tightest) : inside;
    while (left < end) {
        width = std::min(width, end - left);
        for (std::size_t k = 0; k < x.size(); ++k) {
            grid.nodes.push_back(left + 0.5 * width * (1.0 + x[k]));
            grid.weights.push_back(0.5 * width * w[k]);
        }
        left += width;
        width = left < farthest + kMargin ? std::min(2.0 * width, inside) : std::min(kTailGrowth * width, kTailPanel);
    }
    return grid;
}

} // namespace sto_core

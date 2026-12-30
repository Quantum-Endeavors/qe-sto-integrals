#pragma once

// Lebedev-Laikov quadrature on the unit sphere.

#include <cstddef>
#include <vector>

namespace sto_core {

struct AngularRule {
    int degree = 0;              // spherical harmonics up to this degree are integrated exactly
    std::vector<double> points;  // (count, 3), flattened unit vectors
    std::vector<double> weights; // (count,), summing to 4 pi

    [[nodiscard]] std::size_t size() const noexcept { return weights.size(); }
};

// The rule with exactly `points` points. Throws std::invalid_argument when there is none.
[[nodiscard]] AngularRule lebedev_rule(int points);

// The number of points of the smallest tabulated rule exact to at least `degree`.
[[nodiscard]] int lebedev_points(int degree);

} // namespace sto_core

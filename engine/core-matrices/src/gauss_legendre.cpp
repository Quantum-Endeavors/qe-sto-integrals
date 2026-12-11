#include "sto_core/gauss_legendre.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace sto_core {

std::pair<std::vector<double>, std::vector<double>> gauss_legendre(int n) {
    if (n <= 0) {
        throw std::invalid_argument("gauss_legendre: n must be positive");
    }

    std::vector<double> nodes(n);
    std::vector<double> weights(n);

    const double pi = std::numbers::pi;
    const int n_half = (n + 1) / 2; // roots are symmetric about 0

    for (int i = 0; i < n_half; ++i) {
        // Initial guess (asymptotic root location), 1-indexed like the
        // classical formula: root i (from the outside in).
        double x = std::cos(pi * (static_cast<double>(i + 1) - 0.25) / (static_cast<double>(n) + 0.5));

        double p_n = 0.0;
        double p_deriv = 0.0;
        for (int iteration = 0; iteration < 100; ++iteration) {
            double p_prev = 1.0;
            double p_curr = x;
            for (int k = 2; k <= n; ++k) {
                double p_next = ((2.0 * k - 1.0) * x * p_curr - (k - 1.0) * p_prev) / k;
                p_prev = p_curr;
                p_curr = p_next;
            }
            p_n = p_curr;
            p_deriv = static_cast<double>(n) * (x * p_curr - p_prev) / (x * x - 1.0);
            double dx = p_n / p_deriv;
            x -= dx;
            if (std::abs(dx) < 1e-16) {
                break;
            }
        }

        double weight = 2.0 / ((1.0 - x * x) * p_deriv * p_deriv);

        // Symmetric pair: root at +x (index from the top) and -x (from the
        // bottom), both with the same weight.
        int top_index = n - 1 - i;
        int bottom_index = i;
        nodes[top_index] = x;
        weights[top_index] = weight;
        nodes[bottom_index] = -x;
        weights[bottom_index] = weight;
    }

    return {nodes, weights};
}

} // namespace sto_core

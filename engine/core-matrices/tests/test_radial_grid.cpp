// The radial grid must resolve a tight 1s and the most diffuse valence function at
// once: int r^(2n-1) e^(-2 zeta r) dr (a same-centre nuclear-attraction entry) against its
// closed form, up to and beyond the supported exponents (0.45 to 50).

#include "sto_core/quadrature.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

namespace {

// Largest relative error over exponents from alpha_min to alpha_max (factor 1.3) and n = 1..5.
double worst(double r_max, int panels, double refine_for, double alpha_min, double alpha_max) {
    std::vector<double> r, w;
    sto_core::radial_grid(r_max, panels, 22, refine_for, r, w);
    double error = 0.0;
    for (double zeta = alpha_min; zeta <= alpha_max * 1.0000001; zeta *= 1.3) {
        for (int n = 1; n <= 5; ++n) {
            const double a = 2.0 * zeta;
            double sum = 0.0;
            for (size_t i = 0; i < r.size(); ++i) sum += w[i] * std::exp((2 * n - 1) * std::log(a * r[i]) - a * r[i]);
            error = std::max(error, std::abs(sum * a / std::tgamma(2.0 * n) - 1.0));
        }
    }
    return error;
}

} // namespace

int main() {
    int failures = 0;
    // r_max from a single atom's to a long molecule's
    for (double alpha_max : {21.0, 50.0, 400.0, 40000.0}) {
        for (double r_max : {67.0, 80.0, 170.0}) {
            const double error = worst(r_max, 64, alpha_max, 0.45, alpha_max);
            std::printf("alpha_max %g, r_max %g: %.1e\n", alpha_max, r_max, error);
            if (!(error < 2e-12)) {
                std::printf("FAIL: the grid misses a function\n");
                ++failures;
            }
        }
    }
    // The equal panels alone do miss it: the check above can fail.
    if (!(worst(80.0, 64, 0.0, 0.45, 50.0) > 1e-6)) {
        std::printf("FAIL: equal panels should not resolve an exponent of 50\n");
        ++failures;
    }
    // Light atoms on 64 panels keep the plain grid.
    std::vector<double> r, w;
    sto_core::radial_grid(35.0, 64, 22, 5.4, r, w);
    if (r.size() != 64u * 22u) {
        std::printf("FAIL: %zu nodes for hydrogen\n", r.size());
        ++failures;
    }
    return failures > 0;
}

#include "sto_core/same_center.hpp"

#include <cmath>

namespace sto_core {

namespace {

// Exact factorial via lgamma to stay consistent with the norm computation's
// own log-space approach (and to avoid overflow concerns at higher n without
// extra code paths); n here is always a small non-negative integer.
double factorial(int n) { return std::exp(std::lgamma(static_cast<double>(n) + 1.0)); }

} // namespace

double same_center_overlap(
    int n1, int l1, int m1, double alpha1, double norm1,
    int n2, int l2, int m2, double alpha2, double norm2
) {
    if (l1 != l2 || m1 != m2) return 0.0;
    double beta = alpha1 + alpha2;
    double radial = factorial(n1 + n2) / std::pow(beta, n1 + n2 + 1);
    return norm1 * norm2 * radial;
}

double same_center_kinetic(
    int n1, int l1, int m1, double alpha1, double norm1,
    int n2, int l2, int m2, double alpha2, double norm2
) {
    if (l1 != l2 || m1 != m2) return 0.0;

    double p = static_cast<double>(n2 - 1);
    double b0 = p * (p + 1.0) - l2 * (l2 + 1.0);
    double b1 = -2.0 * alpha2 * (p + 1.0);
    double b2 = alpha2 * alpha2;
    double beta = alpha1 + alpha2;

    int k0 = n1 + n2 - 2;
    int k1 = n1 + n2 - 1;
    int k2 = n1 + n2;
    double radial = b0 * factorial(k0) / std::pow(beta, k0 + 1) + b1 * factorial(k1) / std::pow(beta, k1 + 1)
                     + b2 * factorial(k2) / std::pow(beta, k2 + 1);
    return -0.5 * norm1 * norm2 * radial;
}

} // namespace sto_core

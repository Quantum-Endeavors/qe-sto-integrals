#include "sto_core/spherical_harmonics.hpp"

#include <cmath>
#include <numbers>

namespace sto_core {

namespace {

// Associated Legendre P_l^m(cos_theta), m >= 0, WITH the Condon-Shortley
// phase (-1)^m -- the physics/scipy convention (scipy.special.lpmv), not the
// geodesy convention that omits it. Classic stable upward recurrence.
double associated_legendre(int l, int m, double x) {
    double p_mm = 1.0;
    if (m > 0) {
        double somx2 = std::sqrt((1.0 - x) * (1.0 + x)); // sin(theta) >= 0
        double fact = 1.0;
        for (int i = 1; i <= m; ++i) {
            p_mm *= -fact * somx2; // accumulates (-1)^m (2m-1)!! (1-x^2)^{m/2}
            fact += 2.0;
        }
    }
    if (l == m) {
        return p_mm;
    }
    double p_mm1 = x * (2.0 * m + 1.0) * p_mm;
    if (l == m + 1) {
        return p_mm1;
    }
    double p_prev = p_mm;
    double p_curr = p_mm1;
    for (int ll = m + 2; ll <= l; ++ll) {
        double p_next = ((2.0 * ll - 1.0) * x * p_curr - (ll + m - 1.0) * p_prev) / (ll - m);
        p_prev = p_curr;
        p_curr = p_next;
    }
    return p_curr;
}

double log_factorial(int n) {
    double result = 0.0;
    for (int i = 2; i <= n; ++i) {
        result += std::log(static_cast<double>(i));
    }
    return result;
}

// Complex Y_l^m(theta, phi) for m >= 0 (physics/Condon-Shortley convention),
// returned as its real and imaginary parts.
void complex_spherical_harmonic(int l, int m, double theta, double phi, double& re, double& im) {
    double norm = std::sqrt(
        (2.0 * l + 1.0) / (4.0 * std::numbers::pi) * std::exp(log_factorial(l - m) - log_factorial(l + m))
    );
    double p_lm = associated_legendre(l, m, std::cos(theta));
    double amplitude = norm * p_lm;
    re = amplitude * std::cos(m * phi);
    im = amplitude * std::sin(m * phi);
}

} // namespace

double real_spherical_harmonic(int l, int m, double theta, double phi) {
    int abs_m = m < 0 ? -m : m;
    double re, im;
    complex_spherical_harmonic(l, abs_m, theta, phi, re, im);

    if (m == 0) {
        return re;
    }
    double phase = (abs_m % 2 == 0) ? 1.0 : -1.0;
    if (m > 0) {
        return std::numbers::sqrt2 * phase * re;
    }
    return std::numbers::sqrt2 * phase * im;
}

} // namespace sto_core

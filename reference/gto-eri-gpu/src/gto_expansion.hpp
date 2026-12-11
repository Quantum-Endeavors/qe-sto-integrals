#pragma once

/*
 * Host-side pieces of gto-eri-gpu: the STO description, the radial Gaussian expansion, the real
 * solid harmonics and the Boys function.
 *
 * Each normalized STO  chi = N r^(n-1) e^(-zeta r) S_l^m(theta, phi)  is written as
 *
 *     chi = N * S_lm(x, y, z) * r^k e^(-zeta r),     k = n - 1 - l,
 *
 * where S_lm(x, y, z) = r^l S_l^m is the real solid harmonic (an exact Cartesian polynomial)
 * and the radial factor is expanded in s-type Gaussians,
 *
 *     r^k e^(-zeta r) ~= sum_j w_j exp(-a_j r^2).
 *
 * The expansion is not a fit: it is the trapezoid rule, in y = ln(s / zeta^2), applied to the
 * exact Laplace-type representation
 *
 *     e^(-zeta r) = zeta / (2 sqrt(pi)) * int_0^inf s^(-3/2) e^(-zeta^2 / (4 s)) e^(-s r^2) ds
 *
 * differentiated k times with respect to zeta (which brings in a Hermite polynomial). The
 * integrand is analytic in a strip of half-width ~pi/2 around the real y axis and decays
 * double-exponentially at the lower end, so the error falls like exp(-pi^2 / h) in the step h.
 * A decreasing sequence of steps h (kSteps) gives a sequence of integral values that converges
 * geometrically; engine.hpp has the stopping rule.
 *
 * Conventions: real spherical harmonics with the Condon-Shortley phase cancelled, i.e. m = +1 is
 * +x, m = -1 is +y, m = 0 is +z; zeta in bohr^-1, centres in bohr; (12|34) in chemists' notation
 * (docs/conventions.md).
 */

#include <array>
#include <vector>

namespace gto_eri {

    struct Sto {
        int                   n    = 1;
        int                   l    = 0;
        int                   m    = 0;
        double                zeta = 1.0;
        std::array<double, 3> center{0.0, 0.0, 0.0};
    };

    // Largest l accepted (the engine itself has no hard limit; cost grows ~ (l + 1)^12).
    inline constexpr int kMaxL = 4;

    // Throws std::invalid_argument with a human-readable message.
    void validate(const Sto& sto);

    // The trapezoid steps h, one per refinement level. The expansion error falls like
    // exp(-pi^2 / h): ~1e-13 at h = 0.34 for r^0 e^(-zeta r); higher powers r^k need smaller h.
    inline constexpr std::array<double, 10> kSteps{0.8, 0.6, 0.48, 0.4, 0.34, 0.29, 0.25, 0.22, 0.19, 0.17};

    struct Monomial {
        int    i = 0, j = 0, k = 0; // x^i y^j z^k
        double c = 0.0;
    };

    // r^l S_l^m(theta, phi) as a Cartesian polynomial (unit-normalized on the sphere).
    [[nodiscard]] std::vector<Monomial> real_solid_harmonic(int l, int m);

    struct RadialExpansion {
        std::vector<double> exponents; // a_j
        std::vector<double> weights;   // w_j
    };

    // r^k e^(-zeta r) ~= sum_j w_j exp(-a_j r^2) at trapezoid step h. zeta_cusp: the largest
    // exponent of any function on the same centre in the integral (>= zeta); the expansion keeps
    // Gaussians up to exponent ~ zeta_cusp^2 e^15, so it resolves that function's cusp region.
    [[nodiscard]] RadialExpansion expand_radial(int k, double zeta, double h, double zeta_cusp);

    // Boys function F_0 .. F_nmax at T.
    void boys(int nmax, double T, double* F);

} // namespace gto_eri

#pragma once

#include <vector>

#include "sto_core/plan.hpp"

namespace sto_core {

// Exact closed-form S and T for two STOs on different centers (Mulliken's method).
//
// In the pair frame (z from A to B, origin at the midpoint, s = R/2) the prolate spheroidal
// coordinates xi = (r_A + r_B)/R, eta = (r_A - r_B)/R give r_A = s(xi + eta),
// r_B = s(xi - eta), z_A = s(1 + xi eta), z_B = s(xi eta - 1), rho^2 = s^2 (xi^2 - 1)(1 - eta^2)
// and d^3r = s^3 (xi^2 - eta^2) dxi deta dphi. A real STO about either center is
// r^(n-1-l) e^(-zeta r) times a solid harmonic, i.e. a polynomial in (xi, eta) times
// rho^|m| cos/sin(|m| phi). The phi integral selects equal m. With e^(-zeta_a r_A - zeta_b r_B)
// = e^(-p xi - q eta), p = s(zeta_a + zeta_b), q = s(zeta_a - zeta_b), what is left is a finite sum
// of products of one-dimensional moments, all closed form. The expansion variables are chosen
// so the moments are positive and the sum does not cancel:
//
//  - xi = 1 + u always: int_0^inf u^i e^(-p u) du = i!/p^(i+1).
//  - |q| < 4: eta itself, e^(-|q|) int_-1^1 eta^j e^(-q eta) by its power series.
//  - |q| >= 4: eta = sigma (1 - w) about the corner (xi, eta) = (1, sigma), sigma = -sign(q), where
//    the integrand peaks; int_0^2 w^j e^(-|q| w) dw from its positive series (or 1 - tail).
//    The plain expansion in eta reaches the same small value only by cancellation (1e-10 for f
//    functions on Z = 118 against Z = 53).
//
// T uses lap(r^(n-1) e^(-zeta r) Y_lm) = (combination of r^(n-3), r^(n-2), r^(n-1))
// e^(-zeta r) Y_lm, so it is three overlap-type integrals; an r_B^-1 factor cancels against the
// volume element's (xi - eta). Pair-frame integrals are rotated to the molecule with real Wigner
// matrices from an exact angular quadrature.
//
// Validated against an independent converged quadrature (prolate grid, ~2e-13) on benzene and
// lactose (a DZP set) and in tests/test_two_center.cpp, and against 50-digit evaluation of the
// same moments over several STO basis sets (worst absolute error ~1e-13, a QZ4P-type set to Z = 118).

// Overlap <a|b> and kinetic -1/2 <a|lap|b> of two normalized real STOs on centers `ra`, `rb`
// (bohr; must differ). `norm` is the radial normalization as in PlanData::orbital_norms.
void two_center_overlap_kinetic(int na, int la, int ma, double zeta_a, double norm_a, const double ra[3],
                                int nb, int lb, int mb, double zeta_b, double norm_b, const double rb[3],
                                double& overlap, double& kinetic);

// Overwrites every S/T entry whose two orbitals sit on different centers with the exact value
// (both triangles); returns how many upper-triangle entries were written.
long apply_two_center_overlap_kinetic(std::vector<double>& S, std::vector<double>& T, const PlanData& data);

} // namespace sto_core

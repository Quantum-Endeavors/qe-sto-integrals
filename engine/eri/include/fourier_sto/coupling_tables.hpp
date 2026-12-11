#pragma once

/*
 * Geometry-dependent effective nodal operators (the Filon-weighted axial
 * coupling), plus the stable spherical Bessel evaluator the moment
 * generator uses.
 *
 * The exact-angular axial coupling of legendre_coefficients.hpp,
 *
 *   T^m_{ll'}(kD) = 4*pi * sum_n a_bar^{|m|}_{n,ll'} i^n j_n(kD),
 *
 * runs over n of one parity (n = l + l' mod 2), so i^n = i^(l+l') times a
 * real alternating sign. Under the transformed Filon rule the pointwise
 * kernel w_i j_n(k_i D) is replaced by the moment weight W_{i,n}(D)
 * (filon.hpp), giving the real effective nodal operator
 *
 *   tcal^mu_{i,ll'}(D) = 4*pi * sum_n a_bar^mu_{n,ll'} (-1)^((n-l-l')/2) W_{i,n}(D),
 *   Tcal^m_{i,ll'}(D) = i^(l+l') tcal^{|m|}_{i,ll'}(D),
 *
 * and the backends apply i^(l+l') by index arithmetic. These are NOT the
 * pointwise translation matrices T^m(k_i D): they carry the quadrature and
 * are signed, so no pointwise operator-norm or positivity property may be
 * assumed of them. At D = 0 the task path uses W_{i,0}(0) * I directly.
 *
 * Storage is dense per (distance, k node): for each mu in [0, lmax] a full
 * d_mu x d_mu block (d_mu = lmax - mu + 1) in row-major [l - mu][l' - mu]
 * order, blocks concatenated by mu_offsets — sum(d_mu^2) values per row.
 *
 * C++20-clean header: CUDA TUs include it.
 */

#include "fourier_sto/contraction_plan.hpp"
#include "types.hpp"

#include <span>

namespace fourier_sto {

    using std::span;

    class LegendreCoefficients;

    /**
     * j_n(x) for n = 0..n_max written to out (size n_max + 1): power series
     * for small x, Miller's downward recurrence up to x ~ n_max, forward
     * recurrence only where it is well conditioned (x > n_max + margin).
     */
    void spherical_bessel(usize n_max, f64 x, span<f64> out);

    /** The real effective operators for every unique nonzero centre distance. */
    struct EffectiveOperatorTables {
        usize lmax        = 0;
        usize n_k         = 0;
        usize n_distances = 0;
        usize per_k       = 0;
        vec<i32> mu_offsets; // [lmax + 2]
        vec<f64> values;     // [n_distances][n_k][per_k]

        [[nodiscard]] span<const f64> row(usize distance, usize k) const {
            return span<const f64>(values).subspan((distance * n_k + k) * per_k, per_k);
        }
        [[nodiscard]] f64 at(usize distance, usize k, usize mu, usize l, usize l_prime) const {
            const usize dimension = lmax - mu + 1;
            return row(distance, k)[static_cast<usize>(mu_offsets[mu]) + (l - mu) * dimension + (l_prime - mu)];
        }
    };

    /**
     * Assemble the effective operators from the fused-normalization
     * coefficient archive and the moment table W[d][i][n]
     * ([n_distances][n_k][2*lmax + 1], filon.hpp's build_moment_table).
     */
    [[nodiscard]] EffectiveOperatorTables
    build_effective_operators(const LegendreCoefficients& coefficients, usize n_distances,
                              usize n_k, span<const f64> moment_table);

    /** Flat views of the coefficient archive for CUDA TUs. */
    struct CoefficientInputs {
        span<const f64> values;
        vec<i32>        mu_offsets;
        usize           lmax = 0;
        usize           nmax = 0;
    };

    [[nodiscard]] CoefficientInputs extract_coefficient_inputs(const LegendreCoefficients& coefficients);

} // namespace fourier_sto

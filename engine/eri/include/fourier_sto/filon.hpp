#pragma once

/*
 * Transformed Filon radial rule on [0, K] — nodes and geometry-dependent
 * moment weights.
 *
 * With theta = arctan(k/s) and theta_K = arctan(K/s), the pair amplitude is
 * interpolated on N Chebyshev-root nodes of [0, theta_K]. Node ordering
 * (shared with the original Python implementation and the cache): ASCENDING k,
 *
 *   x_i     = -cos((2i+1) pi / (2N)) = cos(phi_i),  phi_i = (2(N-1-i)+1) pi / (2N),
 *   theta_i = theta_K (1 + x_i) / 2,
 *   k_i     = s tan(theta_i).
 *
 * Cardinal functions L_i(x) = (2/N) sum'_n T_n(x_i) T_n(x) (' halves n = 0).
 * The moment weights
 *
 *   W_{i,lambda}(D) = int_0^K L_i(arctan(k/s)) j_lambda(kD) dk
 *                   = (2/N) sum'_n T_n(x_i) mu_{n,lambda}(D),
 *   mu_{n,lambda}(D) = int_0^pi cos(n phi) j_lambda(k(phi) D) |dk/dphi| dphi,
 *
 * are computed by composite Gauss-Legendre quadrature in phi whose panel
 * count grows with D (default_moment_panels) so the Bessel phase advances by
 * at most pi/2 per 16-point panel, followed by the exact Chebyshev synthesis.
 * The Jacobian |dk/dphi| = s sec^2(theta) (theta_K/2) sin(phi) is inside W;
 * the contraction applies no further momentum weight. Weights are signed.
 *
 * D = 0: W_{i,lambda>0}(0) = 0 exactly, W_{i,0}(0) = int_0^K L_i dk.
 *
 * Long-range operator (omega > 0): erf(omega r)/r has the Fourier transform of 1/r times
 * exp(-k^2 / (4 omega^2)). That factor is known and smooth, so it goes into the moments with
 * the Bessel kernel (dk -> exp(-k^2/(4 omega^2)) dk above), not into the interpolated
 * amplitude: nodes, amplitudes and the contraction are those of 1/r.
 *
 * C++20-clean header (CUDA TUs may include it).
 */

#include "types.hpp"

#include <span>

namespace fourier_sto {

    using std::span;

    struct FilonGrid {
        f64      k_max   = 0.0;
        f64      scale   = 0.0;
        usize    n_nodes = 0;
        f64      omega   = 0.0; // 0: 1/r; > 0: erf(omega r)/r
        vec<f64> x;     // ascending Chebyshev roots
        vec<f64> theta; // theta_K (1 + x) / 2
        vec<f64> k;     // s tan(theta), ascending

        [[nodiscard]] static FilonGrid make(f64 k_max, f64 scale, usize n_nodes, f64 omega = 0.0);

        [[nodiscard]] f64 theta_max() const noexcept;
        /** The operator's momentum factor relative to 1/r: 1, or exp(-k^2 / (4 omega^2)). */
        [[nodiscard]] f64 operator_factor(f64 k) const noexcept;
        [[nodiscard]] usize size() const noexcept {
            return n_nodes;
        }
        /** phi_i with x_i = cos(phi_i). */
        [[nodiscard]] f64 phi(usize index) const noexcept;
    };

    /** Gauss-Legendre nodes and weights on [-1, 1] (Newton on P_n). */
    void gauss_legendre(usize order, span<f64> nodes, span<f64> weights);

    /** Gauss-Legendre order per panel of the moment quadrature. */
    inline constexpr usize kMomentPanelOrder = 16;

    /**
     * Panels resolving both the Chebyshev degrees (>= max(48, ceil(N pi / 5)))
     * and the Bessel phase (<= pi/2 per panel: 2 D max|dk/dphi|).
     */
    [[nodiscard]] usize default_moment_panels(const FilonGrid& grid, f64 distance);

    /**
     * W[i][lambda] (row-major [n_nodes][lambda_max + 1]) for one distance.
     * n_panels = 0 selects default_moment_panels. Distance 0 returns the exact
     * zero-displacement specialization.
     */
    [[nodiscard]] vec<f64> moment_weights(const FilonGrid& grid, f64 distance, usize lambda_max,
                                          usize n_panels = 0);

    /** W_{i,0}(0) = int_0^K L_i(arctan(k/s)) dk, one value per node. */
    [[nodiscard]] vec<f64> zero_displacement_weights(const FilonGrid& grid, usize n_panels = 0);

    /**
     * [n_distances][n_nodes][lambda_max + 1] moment table for every unique
     * distance, computed in parallel (threads = 0: the CPUs this process may
     * use, i.e. the hardware count capped by the cgroup CPU quota). With BLAS
     * the per-distance Chebyshev synthesis runs as chunked DGEMMs.
     */
    [[nodiscard]] vec<f64> build_moment_table(const FilonGrid& grid, span<const f64> distances,
                                              usize lambda_max, usize threads = 0);

    /** max |W(M) - W(2M)| over all (node, lambda): the setup's own convergence. */
    [[nodiscard]] f64 moment_refinement_error(const FilonGrid& grid, f64 distance,
                                              usize lambda_max);

    /** T_n(x_i) for n = 0..N-1: [n][i] row-major. */
    [[nodiscard]] vec<f64> chebyshev_matrix(const FilonGrid& grid);

} // namespace fourier_sto

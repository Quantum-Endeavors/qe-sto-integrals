#pragma once

/*
 * The Filon moment-weight table on the device: the GPU counterpart of
 * fourier_sto::build_moment_table (filon.hpp).
 *
 * For every unique centre distance D of the contraction plan,
 *   W_{i,lambda}(D) = (2/N) sum'_n T_n(x_i) mu_{n,lambda}(D),
 *   mu_{n,lambda}(D) = sum_p w_p |dk/dphi|_p cos(n phi_p) j_lambda(k_p D),
 * over the same composite Gauss-Legendre phi quadrature (16 points per panel,
 * default_moment_panels(D) panels) and the same spherical-Bessel regimes as
 * the host table. One kernel fills the quadrature tiles (the Chebyshev
 * polynomials T_n(cos phi_p) and the Bessel-weighted kernel) per distance,
 * one cublasDgemm forms mu, and one more the synthesis to W. The result is
 * [n_distances][n_k][2 lmax + 1], exactly the host table's layout, resident on
 * the device for CudaContraction's `resident_moments`. Agreement with the host
 * table is to rounding (one GEMM over all points instead of 2048-point chunks).
 */

#include "cudax/device_buf.cuh"
#include "ft_eri/tail_rule.hpp"
#include "fourier_sto/filon.hpp"

#include <span>

namespace ft_eri {

    struct MomentReport {
        double prepare_ms   = 0.0; // panel counts, Chebyshev matrix, uploads
        double device_ms    = 0.0; // distance loop including the final synchronization
        size_t n_distances  = 0;
        size_t total_points = 0; // quadrature points over all distances
        size_t max_points   = 0;
        size_t scratch_bytes = 0;
        size_t table_bytes   = 0;
    };

    [[nodiscard]] cudax::DeviceBuf<f64> device_moment_table(const fourier_sto::FilonGrid& grid, std::span<const f64> distances,
                                                            usize lambda_max, MomentReport* report = nullptr);

    struct TailMomentReport {
        double host_ms      = 0.0; // the tail weight table on the host (threads)
        double merge_ms     = 0.0; // the strided copies into the combined table
        usize  n_distances  = 0;
        usize  table_bytes  = 0;   // the tail rows alone
        usize  threads      = 0;
    };

    /**
     * [n_distances][n_low + n_tail][2 lmax + 1]: the device low-band table of
     * device_moment_table with the parity-folded tail weights
     * (tail_rule.hpp, tail_weight_table, host threads) appended to every
     * distance's node axis — the layout the contraction reads for a cache
     * whose momentum axis carries the tail.
     */
    [[nodiscard]] cudax::DeviceBuf<f64> device_moment_table_with_tail(const fourier_sto::FilonGrid& grid,
                                                                      std::span<const f64> distances, usize lambda_max,
                                                                      const TailRule& rule, const TailMomentOptions& tail_options,
                                                                      usize threads, MomentReport* report = nullptr,
                                                                      TailMomentReport* tail_report = nullptr);

    /**
     * The same merged table from a tail weight table already computed on the
     * host ([n_distances][n_tail][2 lmax + 1], tail_weight_table) — what ft_eri
     * uses so the host table overlaps the device generation.
     */
    [[nodiscard]] cudax::DeviceBuf<f64> device_moment_table_with_tail_rows(const fourier_sto::FilonGrid& grid,
                                                                           std::span<const f64> distances, usize lambda_max,
                                                                           std::span<const f64> tail_rows, usize n_tail,
                                                                           MomentReport* report = nullptr,
                                                                           TailMomentReport* tail_report = nullptr);

    /** The zero-displacement weights of the extended axis: W_{i,0}(0) of the Filon grid followed by the rule's g_i. */
    [[nodiscard]] std::vector<f64> extended_zero_weights(const fourier_sto::FilonGrid& grid, const TailRule* rule);

} // namespace ft_eri

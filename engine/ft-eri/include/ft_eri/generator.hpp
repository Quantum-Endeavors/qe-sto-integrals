#pragma once

/*
 * Device generation of the canonical channel payload (radial/values) for an
 * assembled cache: the GPU counterpart of canonical_builder.block_slot_values.
 *
 * Per atom-pair block the numerics are, exactly as in the original Python implementation,
 *   1. the block's (r, u) grid: panelled Gauss-Legendre radii (host, from the
 *      block geometry) x Gauss-Legendre polar nodes; distances and polar
 *      cosines about both centres in the bond frame (X at the origin);
 *   2. axial STO factors N r^{n-1} e^{-alpha r} Pbar_l^m(cos t) per shell and
 *      m, and the Becke switch: one kernel per slot;
 *   3. the product densities h[col][r][u] of every (product, channel) column
 *      and their polar projection rho[L][col][r] = sum_g w_g Pbar_L^M(u_g)
 *      h[col][r][g], fused in one kernel (a thread forms its column's density
 *      row over u in registers and projects it on the column's own degrees;
 *      the densities are never stored);
 *   4. the Bessel operator table B_L[k][r] = w_r r^2 j_L(k_i r): one kernel per
 *      block (shared by both slots);
 *   5. the radial transform R[L][col][k] = sum_r rho[L][col][r] B_L[k][r]:
 *      one cublasDgemmStridedBatched over L for all columns of the block
 *      (both slots, every azimuthal order — the GEMM's N is the block's whole
 *      column count), then the channel coefficient and the scatter into the
 *      payload layout value(c, k, j) at component_value_offsets[c] + k
 *      n_values[c] + j, one kernel.
 * Six launches per two-centre block. Blocks are independent and run
 * round-robin on a few streams, largest first; the payload never leaves the
 * device.
 *
 * Agreement with the Python payload is to rounding (different GEMM summation
 * order), not bitwise: tests/payload_check reports the per-component relative
 * deviation.
 */

#include "cudax/device_buf.cuh"
#include "ft_eri/cache_assembly.hpp"
#include "ft_eri/tail_samples.hpp"

#include <cstddef>

namespace ft_eri {

    struct GeneratorOptions {
        /** Atom-pair blocks in flight, one scratch set and one cuBLAS handle each. */
        size_t streams = 3;
        /**
         * (product, channel) columns per GEMM chunk; a block with more columns
         * (d/f shells: hundreds of products per shell pair) is split. Bounds the
         * per-stream scratch: (lmax+1) max_columns (n_r + n_k) doubles.
         */
        size_t max_columns = 512;
        /** Time every stage with events (serializes the streams; measurement only). */
        bool profile = false;

        // ---- infinite-tail pass (only when assembled.tail is set) ----
        /** Bessel phase k_tail_max dr per 16-point radial panel of the tail grids (tail_samples.hpp); 4 pi is the largest value that leaves the samples at their r_max floor (tests/tail_samples_check), 8 pi loses 1e-9. */
        double tail_phase_per_panel = 12.566370614359172;
        /** Radial-transform strategy of the tail pass: 0 = one cuBLAS GEMM per degree, 1 = one stacked-degree GEMM, 2 = split reduction kernel. */
        int tail_transform = 1;
        /**
         * Leave the same-centre blocks' low-band rows to the exact evaluator (upload_exact_low_samples
         * writes them afterwards): the long-range operator. 1/r keeps the numerical rows.
         */
        bool low_exact_same_center = false;
        /**
         * Generate the same-centre blocks' tail rows numerically too (diagnostic:
         * the production path leaves them to the exact evaluator, which
         * upload_exact_tail_samples writes afterwards).
         */
        bool tail_numeric_same_center = false;
        /** Scratch budget of the tail pass over all its streams (its radial grids are 30-60x finer). */
        size_t tail_scratch_budget_bytes = size_t{2} << 30;
    };

    struct GeneratorReport {
        double prepare_ms = 0.0; // descriptors, constant tables, uploads
        double device_ms  = 0.0; // block loop wall time including the final synchronization
        // Profile mode only: accumulated per-stage device time.
        double bessel_ms = 0.0, axial_ms = 0.0, density_ms = 0.0 /* fused into projection_ms */,
               projection_ms = 0.0, transform_ms = 0.0, scatter_ms = 0.0;
        size_t payload_bytes    = 0;
        size_t scratch_bytes    = 0; // all streams
        size_t descriptor_bytes = 0;
        size_t n_slots          = 0;
        size_t n_units          = 0; // GEMM chunks
        size_t n_columns        = 0;
        size_t max_unit_columns = 0;
        size_t max_slot_tables  = 0;

        // ---- the tail pass ----
        double tail_prepare_ms = 0.0, tail_device_ms = 0.0;
        double tail_bessel_ms = 0.0, tail_axial_ms = 0.0, tail_projection_ms = 0.0, tail_transform_ms = 0.0,
               tail_scatter_ms = 0.0;
        size_t tail_n_r_max       = 0; // largest tail radial grid
        size_t tail_n_r_total     = 0; // sum over the blocks generated numerically
        size_t tail_scratch_bytes = 0;
        size_t tail_streams       = 0;
        size_t tail_blocks        = 0; // blocks generated numerically
    };

    /**
     * The payload of `assembled` on the device, exactly radial/values' flat
     * layout (assembled.canonical.total_values() doubles). Every value is
     * written (the buffer is NaN-filled first, so a layout mistake shows up
     * as NaN downstream rather than as a silent zero). With a tail
     * (assembled.tail), the rows N_low.. of the two-centre components are
     * generated on the refined tail grids at the tail nodes and scaled by
     * 1/v_i^2; the same-centre tail rows stay NaN until
     * upload_exact_tail_samples writes them (unless tail_numeric_same_center).
     */
    [[nodiscard]] cudax::DeviceBuf<f64> generate_payload(const PlanData& plan, const AssembledCache& assembled,
                                                         const GeneratorOptions& options = {},
                                                         GeneratorReport*        report  = nullptr);

    /** Write the exact same-centre tail rows (tail_samples.hpp) into the device payload. */
    void upload_exact_tail_samples(cudax::DeviceBuf<f64>& payload, const AssembledCache& assembled,
                                   const ExactTailSamples& samples);

    /** Write the exact same-centre low-band rows (exact_same_center_low_samples) into the device payload. */
    void upload_exact_low_samples(cudax::DeviceBuf<f64>& payload, const AssembledCache& assembled,
                                  const ExactTailSamples& samples);

} // namespace ft_eri

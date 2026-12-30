#pragma once

/*
 * Which angular degrees each part of a contraction needs, and in which precision.
 *
 * A task's entry is 8 sum_k u_k^T (Tcal_k v_k): u and v are the bra and ket component vectors over
 * the angular degrees L = 0..lmax at momentum node k. Tcal_k is int L_k(k') T(k' D) dk' with T a
 * truncated multiplication by exp(i k'.D) on the sphere, a contraction, so its norm is at most
 *
 *     Lambda_k = int |L_k(k')| (operator factor) dk'                    (node_operator_norms),
 *
 * and leaving the degrees >= L of node k out of the bra changes an entry by at most
 *
 *     8 Lambda_k |u_k restricted to degrees >= L| |v_k|.                                      (*)
 *
 * Rotations keep the norm within a degree, so the norms are those of the sparse channel values. Most
 * products of basis functions are smooth: at small k few degrees matter, at large k the amplitudes
 * themselves are small. With an allowance per entry of `tolerance`, split over the nodes, (*)
 * says per node how many degrees a pair of components needs. The same holds with u and v exchanged, so
 * a component whose own high degrees, or whose partners' high degrees, are negligible against the
 * largest partner in the molecule is not even formed there (cuda/kernels.cuh, own_degrees and
 * partner_degrees). The components of a centre are sorted
 * by that number and cut into classes, so that one GEMM per (bra class, ket class, block of nodes)
 * multiplies a prefix of the rows only.
 *
 * Terms small enough for single precision are not worth separating: on an A100 a large SGEMM runs at
 * 13.7 Tflop/s and a DGEMM, which has its own matrix units, at 18.8.
 *
 * tolerance = 0 keeps every degree.
 *
 * Host code, no CUDA; the norms themselves come from the device (cuda/kernels.cuh, DegreeNormParams).
 */

#include "fourier_sto/filon.hpp"
#include "types.hpp"

#include <span>

namespace fourier_sto {

    /** The tolerance is shared by the degrees left out of the bra and those left out of the ket. */
    inline constexpr f64 kTruncationShares = 2.0;

    /** Lambda_k per node; infinite for the trailing `n_tail` nodes, whose rule this bound does not cover. */
    [[nodiscard]] vec<f64> node_operator_norms(const FilonGrid& grid, usize n_tail);

    /** Consecutive component classes of one centre: class c holds local positions [bounds[c], bounds[c+1]). */
    struct DegreeClasses {
        vec<usize> bounds;
        usize      first_id = 0; // of the centre's classes in the table of tails

        [[nodiscard]] usize size() const noexcept { return bounds.empty() ? 0 : bounds.size() - 1; }
        [[nodiscard]] usize begin(usize c) const noexcept { return bounds[c]; }
        [[nodiscard]] usize count(usize c) const noexcept { return bounds[c + 1] - bounds[c]; }
    };

    /** Equal cuts of `count` sorted components, none much smaller than kMinClassSize. */
    inline constexpr usize kMinClassSize = 192;
    inline constexpr usize kMaxClasses   = 12;
    [[nodiscard]] vec<usize> class_bounds(usize count);

    /**
     * Per class, node and degree L: the largest norm over the class's components of the part with
     * degrees >= L. [class][k][L], L = 0..lmax.
     */
    struct ClassTails {
        vec<f64> values;
        usize    n_k       = 0;
        usize    n_degrees = 0; // lmax + 1

        [[nodiscard]] std::span<const f64> at(usize class_id, usize k) const noexcept {
            return {values.data() + (class_id * n_k + k) * n_degrees, n_degrees};
        }
    };

    /** One GEMM: components [bra_begin, +bra_count) x [ket_begin, +ket_count), degrees [0, degrees). */
    struct GemmBlock {
        usize bra_begin = 0, bra_count = 0;
        usize ket_begin = 0, ket_count = 0;
        usize degrees = 0;
    };

    /**
     * Estimated time of one GEMM on an A100, in microseconds: small products run far below the peak rate,
     * by about size / (size + half) in each dimension. It decides which classes share a GEMM, so it
     * changes the speed and, below the tolerance, which negligible terms are kept.
     */
    inline constexpr f64 kGemmOverheadUs = 8.0;
    inline constexpr f64 kGemmHalfCount  = 80.0;
    inline constexpr f64 kGemmHalfRows   = 250.0;
    inline constexpr f64 kGemmFlopsPerUs = 19.5e6;
    [[nodiscard]] f64 gemm_cost_us(usize bra_count, usize ket_count, f64 rows);

    /**
     * The GEMMs of nodes [k_begin, k_end) of one task: neighbouring classes are joined where one larger
     * GEMM is cheaper than several exact ones. Every node and class of a GEMM uses the largest degree
     * count any of them needs.
     */
    [[nodiscard]] vec<GemmBlock> plan_gemm_blocks(const DegreeClasses& bra, const DegreeClasses& ket,
                                                  const ClassTails& tails, std::span<const f64> operator_norms,
                                                  usize k_begin, usize k_end, f64 tolerance);

} // namespace fourier_sto

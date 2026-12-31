#pragma once

/*
 * Centre-task schedule for the canonical exact-angular contraction.
 *
 * The contraction is organized by unordered pairs (X, Y) of local expansion
 * centres. Each task contracts the contiguous centre-major CANONICAL
 * component slab of X against the slab of Y — producing a dense canonical
 * bra x ket task matrix — then maps that matrix to the GLOBAL (real-orbital
 * product) components of both centres with the block-diagonal canonical ->
 * global transforms K (B_global = K_X B_canonical K_Y^T) and scatters the
 * result into the packed pair-space output through a deterministic
 * segmented ScatterPlan over global components. Both backends consume this
 * plan unchanged.
 *
 * Conventions pinned here (the one place they are defined):
 *  - The outside prefactor (4*pi)^2 / (2*pi^2) = 8 is applied exactly once,
 *    as the alpha of each task's final stacked GEMM (kContractionOutsideFactor).
 *    The other 4*pi lives inside the effective operators (coupling_tables.hpp),
 *    also exactly once. NO momentum weight is applied anywhere else: the
 *    Filon moment weights W_{i,lambda}(D) (Jacobian included) are inside the
 *    effective nodal operators, and the D = 0 path uses W_{i,0}(0) directly.
 *  - A task matrix is column-major [bra][ket] (leading dimension bra_count).
 *  - For a rotated task, D = X_bra - X_ket and rotation_id names the directed
 *    record for exactly that displacement; the same G^(l)(D_hat) applies to
 *    both sides. Frame -> displacement composites are G^(L)(D_hat) Rreal^(L)(Q_f).
 *  - The scatter into the packed output is the closed-form
 *    packed_pair_pair_index of the two owners of a matrix entry (below); no
 *    per-entry table exists.
 *
 * C++20-clean header: CUDA TUs consume it directly (no std::mdspan).
 */

#include "types.hpp"

#include <span>

namespace fourier_sto {

    using std::span;

    class PairCache;
    class RadialValues;

    /** (4*pi)^2 / (2*pi^2), applied exactly once as the final-GEMM alpha. */
    inline constexpr f64 kContractionOutsideFactor = 8.0;

    /** distance_id of a task with zero displacement (no effective operator). */
    inline constexpr usize kNoDistance = static_cast<usize>(-1);

    /** Frame id of the global frame (same-centre blocks). */
    inline constexpr i32 kGlobalFrame = -1;

    /**
     * Packed pair-pair index of the unordered pair (p, q) of canonical pair IDs:
     * the upper triangle of the M x M pair-pair matrix in row-major order,
     * p * (2M - p + 1) / 2 + (q - p) for p <= q.
     *
     * This formula IS the scatter of a task's dense GLOBAL component matrix
     * into the packed result; no per-entry table exists. Entry (a, b) of the
     * matrix (column-major, bra + ket * bra_count) belongs to the owners
     * p = owner[bra_global.begin + a], q = owner[ket_global.begin + b]:
     *  - same-centre task: only a <= b is emitted (owners strictly increase
     *    within a centre, so a <= b <=> p <= q), weight 1, one term per packed
     *    entry;
     *  - two-centre task (X, Y), p == q: the pair's X and Y components meet
     *    once, weight 2 (both ordered cross terms of the self integral);
     *  - two-centre task, p != q, both pairs having a component on X and on Y:
     *    the matrix holds the two cross terms (p_X, q_Y) and (q_X, p_Y) of the
     *    same packed entry; the entry with the lower matrix index adds
     *    m[e_low] + m[e_high] in that order, the other is skipped (this is the
     *    accumulation order of the retired sorted segment tables, so results
     *    are bitwise unchanged);
     *  - otherwise the term is unique, weight 1.
     * A pair has at most one component per centre, so no packed entry receives
     * more than those two terms from one task, and with tasks stream-ordered
     * the accumulation is deterministic without atomics or sorting. Partner
     * lookup needs only pairs/component_ids ([M][2]) and the components'
     * centre rows (ScatterTables). The retired per-entry ScatterPlan tables
     * (one sorted entry per global component pair, ~4x the ERI count, 3.2 GB
     * for a 62-centre alkane) cost most of the planning and upload time and
     * all of the "tables" device memory.
     */
    [[nodiscard]] constexpr usize packed_pair_pair_index(usize pair_p, usize pair_q,
                                                         usize n_pairs) noexcept {
        if (pair_p > pair_q) {
            const usize swap = pair_p;
            pair_p           = pair_q;
            pair_q           = swap;
        }
        return pair_p * (2 * n_pairs - pair_p + 1) / 2 + (pair_q - pair_p);
    }

    /** The scatter's lookup tables (all views into the cache). */
    struct ScatterTables {
        const i32* component_pair_ids;     // [n_global_components] owner pair of each component
        const i32* pair_component_ids;     // [n_pairs][2] global component per slot, -1 = none
        const i32* component_center_rows;  // [n_global_components]
        usize      n_pairs;
    };

    /** Global component of `pair` expanded about centre row `center`, or -1. */
    [[nodiscard]] constexpr i32 pair_component_on_center(const ScatterTables& tables, usize pair,
                                                         i32 center) noexcept {
        for (usize slot = 0; slot < 2; ++slot) {
            const i32 component = tables.pair_component_ids[2 * pair + slot];
            if (component >= 0 && tables.component_center_rows[component] == center) {
                return component;
            }
        }
        return -1;
    }

    /**
     * Canonical -> global map of one centre as CSR over the centre's global
     * components: global[g] = sum_e values[e] * canonical[columns[e]] for
     * e in [row_offsets[g], row_offsets[g+1]), indices local to the centre's
     * ranges. Same-centre blocks contribute unit diagonal entries; two-centre
     * blocks their shell-pair K rows.
     */
    struct CenterTransform {
        IndexRange global_components;
        IndexRange canonical_components;
        vec<i32>   row_offsets; // [global count + 1]
        vec<i32>   columns;
        vec<f64>   values;
    };

    struct CenterTask {
        usize center_x = 0;
        usize center_y = 0;

        /** Computational orientation: ket = smaller canonical set. */
        usize      bra_center = 0;
        usize      ket_center = 0;
        IndexRange bra_components; // canonical
        IndexRange ket_components; // canonical
        usize      bra_count = 0;
        usize      ket_count = 0;
        IndexRange bra_global;
        IndexRange ket_global;
        usize      bra_global_count = 0;
        usize      ket_global_count = 0;

        bool  zero_displacement = false;
        i32   rotation_id       = -1;
        usize distance_id       = kNoDistance;

        /** Distinct bond-frame ids of the task's components (global frame excluded). */
        vec<i32> frames;

        f64 cost = 0.0;

        [[nodiscard]] bool same_center() const noexcept {
            return center_x == center_y;
        }
    };

    /**
     * Host scatter of one task's global matrix (column-major, bra_global_count
     * x ket_global_count) into `output`, with exactly the term order described
     * at packed_pair_pair_index. The CUDA kernel (kernels.cu, scatter_kernel)
     * is this loop with one thread per matrix entry.
     */
    /**
     * scatter_task_matrix over ket columns [b_begin, b_end) only. Distinct columns never
     * write the same packed entry (an entry and its partner write once, from the smaller
     * of the two), so disjoint column ranges can run on different threads.
     */
    template<typename Matrix, typename Output>
    void scatter_task_matrix_columns(const ScatterTables& tables, const CenterTask& task, const Matrix& matrix,
                                     Output& output, usize b_begin, usize b_end) {
        const i32* bra_owners = tables.component_pair_ids + task.bra_global.begin;
        const i32* ket_owners = tables.component_pair_ids + task.ket_global.begin;
        const auto bra_center = static_cast<i32>(task.bra_center);
        const auto ket_center = static_cast<i32>(task.ket_center);
        for (usize b = b_begin; b < b_end; ++b) {
            const auto q = static_cast<usize>(ket_owners[b]);
            if (task.same_center()) {
                for (usize a = 0; a <= b; ++a) {
                    const auto p = static_cast<usize>(bra_owners[a]);
                    output[packed_pair_pair_index(p, q, tables.n_pairs)] += matrix[a + b * task.bra_global_count];
                }
                continue;
            }
            for (usize a = 0; a < task.bra_global_count; ++a) {
                const auto  p      = static_cast<usize>(bra_owners[a]);
                const usize entry  = a + b * task.bra_global_count;
                const usize packed = packed_pair_pair_index(p, q, tables.n_pairs);
                if (p == q) {
                    output[packed] += 2.0 * matrix[entry];
                    continue;
                }
                const i32 q_on_bra = pair_component_on_center(tables, q, bra_center);
                const i32 p_on_ket = pair_component_on_center(tables, p, ket_center);
                if (q_on_bra < 0 || p_on_ket < 0) {
                    output[packed] += matrix[entry];
                    continue;
                }
                const usize partner = (static_cast<usize>(q_on_bra) - task.bra_global.begin)
                                      + (static_cast<usize>(p_on_ket) - task.ket_global.begin) * task.bra_global_count;
                if (entry < partner) {
                    output[packed] += matrix[entry] + matrix[partner];
                }
            }
        }
    }

    template<typename Matrix, typename Output>
    void scatter_task_matrix(const ScatterTables& tables, const CenterTask& task, const Matrix& matrix,
                             Output& output) {
        scatter_task_matrix_columns(tables, task, matrix, output, 0, task.ket_global_count);
    }

    struct DistanceTable {
        vec<f64> values;
        [[nodiscard]] usize size() const noexcept {
            return values.size();
        }
    };

    struct ContractionPlan {
        vec<CenterTask>      tasks; // descending cost
        DistanceTable        distances;
        vec<CenterTransform> transforms; // per centre row

        usize n_pairs     = 0;
        usize packed_size = 0;
        usize n_k         = 0;
        usize n_harmonics = 0; // dense (lmax+1)^2, the D = 0 real path
        usize n_half      = 0; // (lmax+1)(lmax+2)/2: complex operands keep m >= 0 only
        usize lmax        = 0;
        usize m_max       = 0;

        /** Maxima over rotated tasks (stacked workspaces). */
        usize max_bra_count = 0;
        usize max_ket_count = 0;
        /** Largest same-centre canonical count (D = 0 real workspaces). */
        usize max_zero_count = 0;
        usize max_matrix_values        = 0; // canonical bra*ket
        usize max_global_matrix_values = 0; // global bra*ket
        usize max_task_frames          = 0;
    };

    /**
     * Flat, mdspan-free views of everything the backends contract. Spans point
     * into the PairCache, which must outlive every use.
     */
    struct ContractionInputs {
        const RadialValues* radial = nullptr;

        span<const f64> k_nodes;
        span<const f64> theta_nodes;
        span<const f64> chebyshev_x;
        f64             k_max = 0.0;
        f64             k_scale = 0.0;
        f64             omega   = 0.0; // 0: 1/r; > 0: erf(omega r)/r

        span<const c128> rotations; // [n_records][n_rotation_values]
        usize            n_rotation_values = 0;
        vec<i32>         rotation_l_offsets; // [lmax + 2]

        span<const f64> frame_columns; // [n_frames][n_frame_values]
        usize           n_frame_values = 0;
        vec<i32>        frame_column_offsets; // [lmax + 2]
        usize           n_frames = 0;
        usize           m_max    = 0;

        // Canonical components.
        vec<i32> component_n_values;
        vec<i64> component_value_offsets; // [n_components + 1]
        vec<i32> component_frame;
        vec<i32> component_signature;
        // Channels.
        vec<i32> signature_offsets; // [n_signatures + 1]
        vec<i32> channel_signed_order;
        vec<i32> channel_l_begin;
        vec<i32> channel_l_end;
        vec<i32> channel_l_step;
        vec<i32> channel_value_offset;

        vec<i32> harmonic_l;  // [n_harmonics] dense degree-major (D = 0 real path)
        vec<i32> half_degree; // [n_half] degree of each half-spectrum index (m >= 0)

        // The scatter's lookup tables over GLOBAL components and pairs.
        span<const i32> component_pair_ids;    // [n_global_components] owner pair
        span<const i32> pair_component_ids;    // [n_pairs][2] global component per slot (-1 = none)
        span<const i32> component_center_rows; // [n_global_components]
        usize           n_pairs = 0;

        [[nodiscard]] ScatterTables scatter_tables() const noexcept {
            return ScatterTables{component_pair_ids.data(), pair_component_ids.data(),
                                 component_center_rows.data(), n_pairs};
        }

        usize n_components = 0; // canonical
        usize n_k          = 0; // Filon nodes + tail nodes
        usize n_tail       = 0; // trailing tail nodes of the k axis (0 = none)
        usize n_harmonics  = 0;
        usize n_half       = 0;
        usize lmax         = 0;
    };

    /**
     * Half spectrum of the complex displacement-frame operands. The pair
     * densities are real, so in every frame u_{L,-m} = (-1)^(L+m) conj(u_{L,m}),
     * and the coupled ket inherits the same relation (Tcal is real up to the
     * i^(l+l') phase, which is even under m -> -m). The -m term of the
     * contraction is therefore the complex conjugate of the +m term, and
     *
     *     sum_m conj(u_m) v_m = conj(u_0) v_0 + 2 sum_{m>0} Re(conj(u_m) v_m),
     *
     * which is real: only m >= 0 is ever formed, stored or multiplied (the
     * factor 2 rides on the ket), halving the rotate/couple output and the
     * GEMM's K dimension exactly. Index of (degree, m >= 0): L(L+1)/2 + m.
     */
    [[nodiscard]] constexpr usize half_harmonics(usize lmax) noexcept {
        return (lmax + 1) * (lmax + 2) / 2;
    }
    [[nodiscard]] constexpr usize half_index(usize degree, usize m) noexcept {
        return degree * (degree + 1) / 2 + m;
    }

    [[nodiscard]] ContractionPlan build_contraction_plan(const PairCache& cache);

    [[nodiscard]] ContractionInputs extract_contraction_inputs(const PairCache& cache);

    void verify_contraction_plan(const ContractionPlan& plan, const PairCache& cache);

    /**
     * Values in one stacked split-complex workspace: components*2*k_chunk*H,
     * H the half spectrum for the complex path; the same allocation also holds
     * the D = 0 path's dense real vectors (k_chunk*(lmax+1)^2 <= 2*k_chunk*H).
     */
    [[nodiscard]] constexpr usize stacked_values(usize components, usize k_chunk,
                                                 usize n_harmonics) noexcept {
        return components * 2 * k_chunk * n_harmonics;
    }

    /** Bytes per stacked value. */
    inline constexpr usize kStackedValueBytes = sizeof(f64);

    /** The smallest k-chunk select_k_chunk falls back to. */
    inline constexpr usize kMinKChunk = 8;

    /** Sum over mu of d_mu^2 with d_mu = lmax - mu + 1: one operator row per k. */
    [[nodiscard]] constexpr usize tau_values_per_k(usize lmax) noexcept {
        const usize d = lmax + 1;
        return d * (d + 1) * (2 * d + 1) / 6;
    }

    /** Composite column values per frame: sum over L of (2L+1)(2 m_max + 1). */
    [[nodiscard]] constexpr usize composite_values(usize lmax, usize m_max) noexcept {
        return (lmax + 1) * (lmax + 1) * (2 * m_max + 1);
    }

    /**
     * Largest k-chunk from {8, 16, 32, 48, 64, 96, 128, n_k} (clamped to n_k) whose
     * stacked workspaces fit budget_bytes; falls back to the smallest.
     */
    [[nodiscard]] usize select_k_chunk(usize n_k, usize n_harmonics, usize max_bra,
                                       usize max_ket, usize budget_bytes);

} // namespace fourier_sto

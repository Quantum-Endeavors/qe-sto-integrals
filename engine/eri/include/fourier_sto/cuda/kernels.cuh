#pragma once

/*
 * Contraction kernels for the canonical cache: launch-parameter PODs and
 * launch wrappers. All scheduling happens in cuda_contraction.cu; these
 * kernels only transform flat device arrays. Definitions live in
 * kernels.cu; this header is plain C++ and compiles under host compilers.
 *
 * Shared index conventions:
 *  - composite columns: per frame slot, degree L at offset L^2 (2 m_max + 1),
 *    entry [m + L][M' + m_max] (double2 = complex);
 *  - channel values: value(c, k, j) at value_offsets[c] + k * n_values[c] + j;
 *  - stacked workspaces: one column per component, in the centre's class order
 *    (component_order). A column holds consecutive blocks of node_block momentum
 *    nodes; within a block the rows run by degree first, then node, then re/im,
 *    then m, so the degrees below any L are a prefix of the block and a GEMM can
 *    leave out the rest (degree_truncation.hpp).
 */

#include "types.hpp"

#include <cuda_runtime.h>

namespace fourier_sto::cuda {

    /** Tables describing the canonical components and their channels. */
    struct ChannelTables {
        const f64* radial;               // flat channel payload
        const i32* component_n_values;   // [n_components]
        const i64* component_value_offsets;
        const i32* component_frame;      // [n_components], -1 = global frame
        const i32* component_signature;  // [n_components]
        const i32* component_order;      // [n_components] position (class order) -> component
        const i32* signature_offsets;    // [n_signatures + 1]
        const i32* channel_order;        // signed M'
        const i32* channel_l_begin;
        const i32* channel_l_end;
        const i32* channel_l_step;
        const i32* channel_value_offset;
        /**
         * Per component (canonical order) and node, [n_components][n_k]: how many degrees matter
         * (degree_truncation.hpp). own: beyond it the component itself is negligible against the largest
         * partner; partner: beyond it every partner is negligible against this component.
         */
        const unsigned char* own_degrees;
        const unsigned char* partner_degrees;
    };

    /**
     * Gamma_L[m][M'] = sum_{m''} G_L[m][m''] Rreal_L[f][m''][M'] for every frame
     * slot of a task (slot 0 = global frame: Gamma = G columns).
     */
    struct CompositeParams {
        const double2* g_record;         // one directed record
        const i32*     g_degree_offsets; // [lmax + 2]
        const f64*     frame_columns;    // [n_frames][n_frame_values]
        const i32*     frame_offsets;    // [lmax + 2]
        usize          n_frame_values;
        const i32*     slot_frames;      // [n_slots] frame id per slot (-1 global)
        usize          n_slots;
        usize          lmax;
        usize          m_max;
        double2*       out;              // [n_slots][composite_values]
    };

    void launch_composite(const CompositeParams& params, cudaStream_t stream);

    /**
     * Sparse channels -> dense stacked displacement-frame vectors for a
     * contiguous canonical component range; k_tile nodes per block.
     */
    struct RotateParams {
        ChannelTables  tables;
        usize          n_k;
        usize          n_h;
        usize          component_begin;
        usize          component_count;
        const double2* composites;   // [n_slots][composite_values]
        const i32*     frame_slots;  // [n_frames + 1]: frame f -> slot (index f + 1; 0 = global)
        usize          composite_values;
        usize          lmax;
        usize          m_max;
        const i32*     harmonic_degree; // [n_h]
        usize          k_begin;
        usize          k_count;
        int            k_tile;
        /** Stage the frame's composite in shared memory (needs the opt-in limit). */
        bool           composite_in_shared;
        usize          node_block;   // nodes per block of rows
        f64*           out;          // [component][stacked rows of k_count nodes]
    };

    /**
     * Raise the dynamic shared-memory limit of the rotate/couple kernels to
     * `bytes` (cudaFuncSetAttribute); returns false when the device cannot
     * grant it, in which case callers must run with composite_in_shared = false.
     */
    [[nodiscard]] bool configure_shared_memory(usize bytes);

    void launch_rotate(const RotateParams& params, int block_threads, cudaStream_t stream);

    /** Fused sparse rotation + effective-operator application (ket side). */
    struct CoupleParams {
        RotateParams base;
        const f64*   tcal;           // [n_k][per_k] for the task's distance
        usize        per_k;
        const i32*   tcal_mu_offsets;
    };

    void launch_couple(const CoupleParams& params, int block_threads, cudaStream_t stream);

    /**
     * D = 0 path: dense real global-frame reconstruction (stacked like the rest, without re/im),
     * optionally scaled by W_{i,0}(0) (weights == nullptr: unscaled).
     */
    struct ReconstructParams {
        ChannelTables tables;
        usize         n_k;
        usize         n_h;
        usize         component_begin;
        usize         component_count;
        const f64*    frame_columns;
        const i32*    frame_offsets;
        usize         n_frame_values;
        usize         m_max;
        const f64*    weights; // [n_k] or nullptr
        usize         k_begin;
        usize         k_count;
        usize         node_block;
        f64*          out;     // [component][stacked rows of k_count nodes]
    };

    void launch_reconstruct(const ReconstructParams& params, int block_threads, cudaStream_t stream);

    /**
     * Norms of the canonical components per node and degree (degree_truncation.hpp), one thread per
     * (component, node). class_tails: per class, node and L, the largest norm of the degrees >= L.
     * own_degrees, partner_degrees, keys (all or none): the numbers of degrees that ChannelTables
     * describes, and per component the work left when only own_degrees are kept -- the order the classes
     * are cut in. class_tails and keys are accumulated: clear them first.
     */
    inline constexpr usize kMaxTruncationDegrees = 64;
    struct DegreeNormParams {
        ChannelTables tables;
        usize         n_components;
        usize         n_k;
        usize         n_degrees;       // lmax + 1 <= kMaxTruncationDegrees
        const i32*    component_class; // [n_components]
        f64*          class_tails;     // [n_classes][n_k][n_degrees] or nullptr
        const f64*    largest;         // [n_k][n_degrees]: the largest tails, over the norm that is negligible
        unsigned char* own_degrees;    // [n_components][n_k] or nullptr
        unsigned char* partner_degrees;
        i32*          keys;            // [n_components]
    };

    void launch_degree_norms(const DegreeNormParams& params, cudaStream_t stream);

    /** Effective operator assembly: one thread per (k, flat entry). */
    struct OperatorParams {
        const f64* moments;          // [n_k][n_orders] rows of one distance
        const f64* coefficients;
        const i32* coeff_mu_offsets;
        const i32* entry_mu;
        const i32* entry_l;
        const i32* entry_lp;
        usize      per_k;
        usize      n_k;
        usize      lmax;
        usize      n_orders;
        f64*       tcal;             // [n_k][per_k]
    };

    void launch_operator(const OperatorParams& params, cudaStream_t stream);

    /**
     * CSR transform of the task matrix. Left: tmp[g, b] = sum_e v_e B[col_e, b]
     * over the bra centre's rows (tmp: bra_global x ket_canonical, column-
     * major). Right: out[g, g'] = sum_e v_e tmp[g, col_e] over the ket
     * centre's rows.
     */
    struct TransformParams {
        const i32* row_offsets; // this centre's CSR rows (base already applied)
        const i32* columns;
        const f64* values;
        usize      n_rows;      // global count of the centre
        usize      n_other;     // columns of the matrix being transformed
        const f64* in;          // column-major
        usize      in_ld;
        f64*       out;         // column-major
        usize      out_ld;
        bool       left;        // left: rows index bra; right: rows index ket
    };

    void launch_transform(const TransformParams& params, cudaStream_t stream);

    /**
     * Closed-form scatter of a task's GLOBAL matrix into the packed output —
     * fourier_sto::scatter_task_matrix (contraction_plan.hpp) with one thread
     * per matrix entry (a, b): owners p = bra_owners[a], q = ket_owners[b];
     * same-centre tasks emit a <= b only; p == q weighs 2; when both pairs have
     * components on both task centres the two cross terms of one packed entry
     * are added by the lower-indexed entry's thread in matrix-index order and
     * the other thread skips. No two threads of a task write the same packed
     * entry, so the accumulation is race-free and, with tasks stream-ordered,
     * deterministic (and bitwise identical to the retired segment tables).
     */
    struct ScatterParams {
        const i32* bra_owners;            // [bra_count] pair id of each bra global component
        const i32* ket_owners;            // [ket_count]
        const i32* pair_component_ids;    // [n_pairs][2] global component per slot (-1 = none)
        const i32* component_center_rows; // [n_global_components]
        usize      bra_begin;             // first global component of the bra centre
        usize      ket_begin;
        i32        bra_center;
        i32        ket_center;
        usize      bra_count;
        usize      ket_count;
        usize      n_pairs;
        bool       same_center;
        const f64* matrix;                // column-major, leading dimension bra_count
        f64*       output;                // holds packed indices [output_begin, output_end)
        u64        output_begin;
        u64        output_end;
    };

    void launch_scatter(const ScatterParams& params, cudaStream_t stream);

} // namespace fourier_sto::cuda

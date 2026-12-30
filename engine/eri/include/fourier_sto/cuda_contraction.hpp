#pragma once

/*
 * CUDA contraction backend for the canonical (format 6) cache.
 *
 * Everything is resident: the canonical channel payload (~10-40x smaller
 * than the retired dense table), the directed G records, the frame rotation
 * columns, the moment-weight table, and the reusable workspaces are uploaded
 * once. Tasks alternate between two *sets* (workspaces, task matrices, a
 * GEMM stream and an Lt workspace each); one *prep* stream serves both. Per
 * task: prep (composite, operator, rotate, couple) on the prep stream into
 * the set's stacked buffers, then GEMM + transform on the set's GEMM stream,
 * then the scatter — on the same stream, but ordered after the previous
 * task's scatter by an event. Consequences: the rotation/coupling of task t+1
 * overlaps the GEMM of task t (bandwidth-bound vs compute-bound), and the
 * GEMMs of tasks t and t+1 overlap each other (the skinny 390x390x100k
 * DGEMMs of a heavy-atom pair fill only ~60 % of a V100 alone). Events keep
 * every hazard ordered: a GEMM waits for its set's prep, a prep waits for the
 * GEMM that last read the set, a scatter waits for the previous scatter. The
 * packed output is accumulated in task order on stream-ordered scatters, so
 * the result is bitwise identical to the single-stream schedule
 * (`pipeline = false` restores that schedule for measurement). The stages:
 *
 *   composite    Gamma_L = G^(L)(D_hat) Rreal^(L)(Q_f) for every frame of the
 *                task (|M'| <= m_max columns only) — a few thousand values
 *                per frame, rebuilt per task, never persisted;
 *   operator     Tcal_i^mu(D) assembled from the moment table for the task's
 *                distance (cached across consecutive tasks of one distance);
 *   rotate       bra: sparse channels -> stacked split-complex displacement-
 *                frame vectors (kernels.cuh) over the half spectrum
 *                m >= 0 (contraction_plan.hpp, half_harmonics; <= 2 terms per
 *                output value, several k per block);
 *   couple       ket: the same sparse rotation into shared memory, then the
 *                fixed-m effective operator (m > 0 outputs doubled), stacked;
 *   GEMM         alpha = 8; per block of node_block nodes and per pair of
 *                component classes, over the lowest degrees; higher ones are
 *                left out where a bound shows they cannot matter
 *                (degree_truncation.hpp);
 *   D = 0        global-frame real reconstruction (plain and W_{i,0}(0)-
 *                weighted) and a real GEMM;
 *   transform    B_global = K_X B K_Y^T through the per-centre CSR maps;
 *   scatter      closed-form accumulation into the packed output: every entry
 *                of the global matrix lands on packed_pair_pair_index of its
 *                two owners (no entry tables; contraction_plan.hpp).
 *
 * Construction fails loudly with a byte breakdown when the resident set plus
 * workspaces would not fit the device's free memory.
 */

#include "cudax/device_buf.cuh"
#include "cudax/pinned_buf.cuh"
#include "cudax/stream.cuh"
#include "fourier_sto/contraction_plan.hpp"
#include "fourier_sto/coupling_tables.hpp"
#include "fourier_sto/cuda/blas.cuh"
#include "fourier_sto/cuda/kernels.cuh"
#include "fourier_sto/degree_truncation.hpp"
#include "fourier_sto/filon.hpp"
#include "fourier_sto/rotation_source.hpp"
#include "types.hpp"

#include <array>
#include <functional>
#include <future>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace fourier_sto {

    using std::span;

    class PairCache;
    class LegendreCoefficients;

    struct CudaContractionOptions {
        usize k_chunk            = 0; // 0 = auto (largest that fits)
        usize memory_margin_bytes = usize{512} << 20;
        /** 0 = per-architecture default; warp multiples only. */
        int rotate_block_threads = 0;
        int couple_block_threads = 0;
        /** Nodes handled per rotate block (Gamma reuse); 0 = default. */
        int rotate_k_tile = 0;
        /**
         * Stage each frame's composite columns in shared memory. Off by
         * default: the ~50 KiB staging limits the rotate/couple kernels to
         * one block per SM (measured 1.9x slower on caffeine than reading the
         * L2-resident composites directly).
         */
        bool composite_in_shared = false;
        /**
         * Overlap the prep of task t+1 with the GEMM of task t, and the GEMMs
         * of consecutive tasks with each other (two sets, three streams). Off
         * makes the prep stream wait for each GEMM, which serializes the
         * whole schedule — kept for measurement; results are identical.
         */
        bool pipeline = true;
        bool profile  = true;
        bool progress = false;
        /** Host threads for the moment table; 0 = the CPUs this process may use (cgroup quota aware). */
        usize moment_threads = 0;
        /**
         * Allowance per entry (absolute, in units of an ERI) for the angular degrees that are left out;
         * degree_truncation.hpp has the bound. It is rigorous, so actual changes are far smaller. 0, the
         * default, keeps every degree.
         */
        f64 tolerance = 0.0;
        /** Momentum nodes per GEMM: fewer follow the needed degrees more closely, more make larger GEMMs. */
        usize node_block = 8;
        /**
         * Packed ERI values held on the device at once. 0 = the whole tensor when it fits
         * (the historical behaviour), otherwise auto-sized chunks. Chunked runs
         * (run_chunked) repeat every task that can reach a chunk and keep only that
         * chunk's entries in the scatter: each entry still accumulates the same terms in
         * the same task order, so results are bitwise identical to an unchunked run.
         */
        usize output_chunk_values = 0;
        /**
         * Where the packed tensor accumulates when it doesn't fit on the device.
         * Auto: the host when it fits in available host memory (one pass: each task's
         * global matrix is copied back and scattered by a host thread pool, overlapped
         * with the next tasks -- same terms, same task order, so bitwise identical), else
         * device chunks (run_chunked's repeated passes). Device / Host force one.
         */
        enum class OutputPlacement { Auto, Device, Host };
        OutputPlacement output_placement = OutputPlacement::Auto;
        /** Device memory the plan may use: min(this, cudaMemGetInfo's free); 0 = all free memory.
         *  Lets a test put the plan in a tight spot on any GPU. */
        usize device_memory_limit_bytes = 0;
        /**
         * Called once per device chunk (run_chunked, device output only), after the chunk's values are
         * complete on the device and before they are copied to the host: (packed begin, device
         * pointer, count). The callee may update the values in place (ft_eri adds the momentum tail
         * here) and must finish its own device work before returning.
         */
        std::function<void(usize, f64*, usize)> device_chunk_hook;
    };

    struct CudaMemoryReport {
        usize total_bytes       = 0;
        usize free_before_bytes = 0;
        usize radial_bytes      = 0; // canonical channel payload
        usize static_bytes      = 0; // rotations + frames + tables + owners + transforms
        usize moment_bytes      = 0;
        usize operator_bytes    = 0; // one distance's effective operator
        usize composite_bytes   = 0;
        usize output_bytes      = 0; // the device output buffer (one chunk)
        usize output_chunks     = 1; // passes over the tasks needed to cover the packed tensor
        bool  host_output       = false; // accumulated on the host (output_bytes is then 0)
        usize workspace_sets    = 2; // 1 when two do not fit
        usize workspace_bytes   = 0; // stacked bra/ket + matrices
        usize fixed_bytes       = 0; // everything but the output and the bra/ket workspaces (margin included)
        usize min_workspace_bytes = 0; // the bra/ket workspaces at the smallest k-chunk
        usize margin_bytes         = 0;
        usize remaining_bytes      = 0;
        usize k_chunk              = 0;
        usize h5_read_calls        = 0;
        bool  composite_in_shared  = false;
    };

    struct CudaStageTimings {
        f64 upload_ms    = 0.0;
        f64 moments_ms   = 0.0; // host moment table
        f64 plan_ms      = 0.0; // degree norms and component classes
        f64 composite_ms = 0.0;
        f64 operator_ms  = 0.0;
        f64 rotate_ms    = 0.0;
        f64 couple_ms    = 0.0;
        f64 gemm_ms      = 0.0;
        f64 transform_ms = 0.0;
        f64 scatter_ms   = 0.0;
        f64 total_ms     = 0.0;
    };

    struct CudaGemmWork {
        f64 all_flops    = 0.0;
        f64 flops        = 0.0; // done; the others were left out
        usize gemms      = 0;
    };

    class CudaContraction {
      public:
        /**
         * `resident_payload` (optional): the canonical channel payload already
         * on the device, exactly radial/values' flat layout; it is adopted
         * instead of being read from the cache and uploaded (a detached
         * in-memory cache has no host-readable payload at all).
         * `rotation_source` (optional): supplies each task's directed rotation
         * record on demand instead of the cache's stored table, which is then
         * neither required nor uploaded. `resident_moments` (optional): the
         * Filon moment table build_moment_table would produce for the plan's
         * distances ([n_distances][n_k][2 lmax + 1]), already on the device;
         * it is adopted and the host table is neither built nor uploaded
         * (moment_table() is then empty). All three are what ft-eri uses to
         * run the contraction on a cache it generated on the device.
         * `resident_zero_weights` (optional, host, one value per k node):
         * replaces the W_{i,0}(0) the constructor computes from the Filon
         * grid. A cache whose momentum axis carries an infinite-tail extension
         * (metadata.tail.n_nodes > 0) requires both resident tables, since
         * only their producer knows the tail rule.
         */
        CudaContraction(const PairCache& cache, const LegendreCoefficients& coefficients,
                        const ContractionPlan& plan, const CudaContractionOptions& options = {},
                        cudax::DeviceBuf<f64> resident_payload = {},
                        RotationRecordSource* rotation_source = nullptr,
                        cudax::DeviceBuf<f64> resident_moments = {},
                        span<const f64> resident_zero_weights = {});
        ~CudaContraction();

        CudaContraction(const CudaContraction&)            = delete;
        CudaContraction& operator=(const CudaContraction&) = delete;
        CudaContraction(CudaContraction&&)                 = delete;
        CudaContraction& operator=(CudaContraction&&)      = delete;

        void run(span<f64> packed_output);

        /**
         * One packed chunk [offset, offset + values.size()) of the tensor, in order; the
         * span is only valid during the call.
         */
        using ChunkSink = std::function<void(usize offset, span<const f64> values)>;
        /** Contract the whole tensor chunk by chunk (memory_report().output_chunks passes). */
        void run_chunked(const ChunkSink& sink);

        [[nodiscard]] const CudaMemoryReport& memory_report() const noexcept { return memory_; }
        [[nodiscard]] const CudaStageTimings& timings() const noexcept { return stage_timings_; }
        [[nodiscard]] usize k_chunk() const noexcept { return k_chunk_; }
        /** What the GEMMs of the last run multiplied, in flops, next to all degrees in double precision. */
        [[nodiscard]] const CudaGemmWork& gemm_work() const noexcept { return work_; }
        [[nodiscard]] span<const f64> moment_table() const noexcept { return moments_host_; }

        // ---- Validation surface (mirrors CpuContraction's hooks) ----------
        [[nodiscard]] vec<c128> composite_debug(usize task_index, i32 frame);
        [[nodiscard]] vec<f64>  operator_debug(usize task_index);
        [[nodiscard]] vec<f64>  transformed_task_matrix(usize task_index);

      private:
        void ensure_composites(const CenterTask& task, cudax::StageTimer& timer);
        void ensure_operator(const CenterTask& task, cudax::StageTimer& timer);
        /** The prep stream waits until the GEMM that last read `set` is done. */
        void begin_unit(usize set);
        /** Prep of `set` is complete: its GEMM stream may read it. */
        void hand_over_unit(usize set);
        /** The GEMM of `set` is enqueued: mark the set reusable once it completes. */
        void finish_unit(usize set);
        void synchronize_streams();
        [[nodiscard]] i32 composite_slot(const CenterTask& task, i32 frame) const;
        /** Sorts every centre's components into classes and measures the classes (uses radial_). */
        void build_classes(f64& elapsed_ms);
        /** The GEMMs of one k-chunk of a task, from the set's workspaces into its two matrices. */
        void multiply(const CenterTask& task, usize set, usize k_begin, usize k_count);
        [[nodiscard]] cuda::ChannelTables channel_tables() const;
        [[nodiscard]] cuda::RotateParams rotate_params(const CenterTask& task, bool ket_side, usize k_begin,
                                                       usize k_count, usize set);
        void run_task(const CenterTask& task, usize task_index, cudax::StageTimer& timer);

        const ContractionPlan* plan_;
        CudaContractionOptions options_;
        ContractionInputs      inputs_;
        FilonGrid              grid_;
        RotationRecordSource*  rotation_source_ = nullptr; // null: records come from rotations_

        cudax::Stream                 stream_;       // prep: composite, operator, rotate, couple
        std::array<cudax::Stream, 2>  gemm_streams_; // per set: GEMM, transform, scatter
        cuda::CublasHandle            blas_;
        std::array<cudax::Event, 2>   prep_done_;
        std::array<cudax::Event, 2>   gemm_done_;
        std::array<bool, 2>           set_used_{false, false};
        usize                         n_sets_ = 2;
        cudax::Event                  scatter_done_;
        bool                          scatter_pending_ = false;
        /** The packed range [begin, end) the current pass keeps (run_chunked). */
        u64                           output_begin_ = 0;
        u64                           output_end_   = 0;
        usize                         output_chunk_values_ = 0;
        /** Per task: a superset [first, last] of the packed indices its scatter can touch. */
        std::vector<std::pair<u64, u64>> task_packed_ranges_;
        /** Host accumulation (OutputPlacement::Host): pinned per-set copies of the global
         *  matrix, the event they're ready on, and the chain of in-order scatter jobs. */
        bool                                 host_output_ = false;
        f64*                                 host_target_ = nullptr;
        std::array<cudax::PinnedBuf<f64>, 2> host_matrix_;
        std::array<cudax::Event, 2>          host_matrix_ready_;
        std::array<std::shared_future<void>, 2> host_scatter_done_;
        std::shared_future<void>             last_host_scatter_;
        usize                                host_threads_ = 1;
        void                                 run_host(f64* target);

        int  rotate_block_ = 0;
        int  couple_block_ = 0;
        int  rotate_k_tile_ = 0;
        bool composite_in_shared_ = false;

        // Resident data.
        cudax::DeviceBuf<f64>     radial_;
        cudax::DeviceBuf<unsigned char> own_degrees_;     // ChannelTables::own_degrees
        cudax::DeviceBuf<unsigned char> partner_degrees_;
        cudax::DeviceBuf<double2> rotations_;
        cudax::DeviceBuf<i32>     rotation_offsets_;
        cudax::DeviceBuf<f64>     frame_columns_;
        cudax::DeviceBuf<i32>     frame_offsets_;
        cudax::DeviceBuf<i32>     harmonic_degree_;
        cudax::DeviceBuf<i32>     component_n_values_;
        cudax::DeviceBuf<i64>     component_value_offsets_;
        cudax::DeviceBuf<i32>     component_frame_;
        cudax::DeviceBuf<i32>     component_signature_;
        cudax::DeviceBuf<i32>     component_order_; // [n_components] class order -> component
        cudax::DeviceBuf<i32>     signature_offsets_;
        cudax::DeviceBuf<i32>     channel_order_;
        cudax::DeviceBuf<i32>     channel_l_begin_;
        cudax::DeviceBuf<i32>     channel_l_end_;
        cudax::DeviceBuf<i32>     channel_l_step_;
        cudax::DeviceBuf<i32>     channel_value_offset_;
        cudax::DeviceBuf<f64>     moments_;      // [n_distances][n_k][2 lmax + 1]
        cudax::DeviceBuf<f64>     zero_weights_; // [n_k]
        cudax::DeviceBuf<f64>     coeff_values_;
        cudax::DeviceBuf<i32>     coeff_offsets_;
        cudax::DeviceBuf<i32>     entry_mu_;
        cudax::DeviceBuf<i32>     entry_l_;
        cudax::DeviceBuf<i32>     entry_lp_;
        cudax::DeviceBuf<i32>     tcal_mu_offsets_;

        // Per-centre transforms (concatenated CSR) and the scatter's lookup
        // tables (contraction_plan.hpp, ScatterTables).
        cudax::DeviceBuf<i32> transform_row_offsets_;
        cudax::DeviceBuf<i32> transform_columns_;
        cudax::DeviceBuf<f64> transform_values_;
        vec<usize>            transform_row_base_;   // per centre: offset into row_offsets_
        vec<usize>            transform_entry_base_; // per centre: offset into columns/values
        cudax::DeviceBuf<i32> component_owners_;       // [n_global_components]
        cudax::DeviceBuf<i32> pair_component_ids_;     // [n_pairs][2]
        cudax::DeviceBuf<i32> component_center_rows_;  // [n_global_components]

        // Per-task state (prep stream only).
        cudax::DeviceBuf<double2> composites_;     // [max_task_frames + 1][composite_values]
        cudax::DeviceBuf<i32>     frame_slots_;    // [n_frames + 1] frame -> composite slot (per task)
        cudax::DeviceBuf<i32>     slot_frames_;    // [max_task_frames + 1] composite slot -> frame
        vec<i32>                  frame_slots_host_;
        // Pinned staging for the two small per-task tables, double-buffered so
        // the asynchronous copies of one task never race the next task's fill.
        std::array<cudax::PinnedBuf<i32>, 2> frame_slots_pinned_;
        std::array<cudax::PinnedBuf<i32>, 2> slot_frames_pinned_;
        std::array<cudax::Event, 2>          tables_copied_;
        usize                                composite_counter_ = 0;
        const CenterTask*         composite_task_ = nullptr;
        cudax::DeviceBuf<f64>     tcal_;           // [n_k][per_k]
        i64                       tcal_distance_ = -1;

        // Output and reusable workspaces (two alternating sets).
        cudax::DeviceBuf<f64> output_;
        std::array<cudax::DeviceBuf<f64>, 2> bra_workspace_;
        std::array<cudax::DeviceBuf<f64>, 2> ket_workspace_;
        std::array<cudax::DeviceBuf<f64>, 2> matrix_;        // the DGEMMs' part of the task matrix
        std::array<cudax::DeviceBuf<f64>, 2> transform_tmp_;
        std::array<cudax::DeviceBuf<f64>, 2> global_matrix_;

        vec<f64> moments_host_;
        usize    k_chunk_ = 0;

        // Degree truncation (degree_truncation.hpp).
        vec<f64>           operator_norms_; // [n_k]
        vec<DegreeClasses> classes_;        // per centre row
        ClassTails         class_tails_;
        vec<i32>           position_of_component_; // [n_components] position within the centre's class order
        CudaGemmWork       work_;

        CudaMemoryReport memory_;
        CudaStageTimings stage_timings_;
    };

} // namespace fourier_sto

#include "fourier_sto/cuda_contraction.hpp"

#include "cudax/check.cuh"
#include "cudax/runtime.hpp"
#include "fourier_sto/legendre_coefficients.hpp"
#include "fourier_sto/pair_cache.hpp"
#include "fourier_sto/radial_dataset.hpp"
#include "fourier_sto/threads.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

namespace fourier_sto {

    namespace {

        using cudax::DeviceBuf;
        using cudax::StageTimer;

        static_assert(sizeof(c128) == sizeof(double2));

        [[nodiscard]] f64 host_elapsed_ms(std::chrono::steady_clock::time_point since) {
            return std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - since).count();
        }

        [[nodiscard]] int default_rotate_block_threads(int /*compute_major*/) { return 256; }
        [[nodiscard]] int default_couple_block_threads(int /*compute_major*/) { return 256; }
        [[nodiscard]] int default_rotate_k_tile(int /*compute_major*/) { return 8; }

        /** Alternating stacked bra/ket workspace sets (prep of one overlaps the GEMM of the other). */
        constexpr usize kWorkspaceSets = 2;

        [[nodiscard]] const ContractionPlan& require_runtime(const ContractionPlan& plan) {
            if (!cudax::runtime_available()) {
                throw std::runtime_error("no CUDA device is available");
            }
            return plan;
        }

        template<typename T>
        [[nodiscard]] DeviceBuf<T> upload(std::span<const T> values) {
            DeviceBuf<T> buffer{values.size()};
            if (!values.empty()) {
                buffer.copy_from_host(values);
            }
            return buffer;
        }

        template<typename T>
        [[nodiscard]] DeviceBuf<T> upload(const vec<T>& values) {
            return upload(std::span<const T>{values});
        }

    } // namespace

    CudaContraction::CudaContraction(const PairCache& cache, const LegendreCoefficients& coefficients,
                                     const ContractionPlan& plan, const CudaContractionOptions& options,
                                     DeviceBuf<f64> resident_payload, RotationRecordSource* rotation_source,
                                     DeviceBuf<f64> resident_moments, span<const f64> resident_zero_weights) :
        plan_(&require_runtime(plan)),
        options_(options),
        inputs_(extract_contraction_inputs(cache)),
        rotation_source_(rotation_source),
        stream_(),
        gemm_streams_(),
        handles_(gemm_streams_[0].get()),
        matmuls_(options.lt_workspace_bytes, kWorkspaceSets) {
        const auto coefficient_inputs = extract_coefficient_inputs(coefficients);
        if (coefficient_inputs.lmax != inputs_.lmax) {
            throw std::runtime_error("coefficient archive lmax (" + std::to_string(coefficient_inputs.lmax)
                                     + ") does not match the cache lmax (" + std::to_string(inputs_.lmax) + ")");
        }
        // The Filon grid covers the low band only; tail nodes (if any) follow it on the same axis.
        const usize n_low = inputs_.n_k - inputs_.n_tail;
        grid_ = FilonGrid::make(inputs_.k_max, inputs_.k_scale, n_low);
        for (usize i = 0; i < n_low; ++i) {
            if (std::abs(grid_.k[i] - inputs_.k_nodes[i]) > 1e-12 * std::max(1.0, inputs_.k_nodes[i])) {
                throw std::runtime_error("cache k nodes disagree with the Filon grid definition");
            }
        }
        if (inputs_.n_tail > 0 && (resident_moments.empty() || resident_zero_weights.empty())) {
            throw std::invalid_argument("a tail-extended cache needs a resident moment table and resident "
                                        "zero-displacement weights covering its tail nodes");
        }

        const auto info = cudax::device_info();
        rotate_block_   = options_.rotate_block_threads != 0 ? options_.rotate_block_threads
                                                             : default_rotate_block_threads(info.compute_major);
        couple_block_   = options_.couple_block_threads != 0 ? options_.couple_block_threads
                                                             : default_couple_block_threads(info.compute_major);
        rotate_k_tile_  = options_.rotate_k_tile > 0 ? options_.rotate_k_tile : default_rotate_k_tile(info.compute_major);

        const usize n_half  = inputs_.n_half;      // complex half spectrum (rotate/couple/GEMM)
        const usize lmax    = inputs_.lmax;
        const usize m_max   = inputs_.m_max;
        const usize n_comp  = composite_values(lmax, m_max);
        const usize per_k   = tau_values_per_k(lmax);
        const usize n_orders = 2 * lmax + 1;

        cudaDeviceProp properties{};
        CUDAX_CHECK(cudaGetDeviceProperties(&properties, 0));
        // The rotated vector itself must fit; the composite is staged in
        // shared memory only when the device grants the opt-in limit.
        const usize vector_bytes = 2 * n_half * sizeof(f64);
        if (vector_bytes > properties.sharedMemPerBlock) {
            throw std::runtime_error("the half spectrum exceeds the per-block shared-memory budget");
        }
        const usize staged_bytes = (2 * n_comp + 2 * n_half) * sizeof(f64);
        composite_in_shared_ = options_.composite_in_shared
                               && staged_bytes <= static_cast<usize>(properties.sharedMemPerBlockOptin)
                               && cuda::configure_shared_memory(staged_bytes);
        for (const CenterTask& task : plan_->tasks) {
            if (std::max(task.bra_count, task.ket_count) > usize{65535}) {
                throw std::runtime_error("a center's component count exceeds the kernel grid limit");
            }
        }

        // ---- Host-side tables -------------------------------------------
        const auto moments_start = std::chrono::steady_clock::now();
        if (resident_moments.empty()) {
            moments_host_ = build_moment_table(grid_, plan_->distances.values, 2 * lmax, options_.moment_threads);
        } else if (resident_moments.size() != plan_->distances.size() * inputs_.n_k * n_orders) {
            throw std::invalid_argument("resident moment table has the wrong size for this plan ("
                                        + std::to_string(resident_moments.size()) + " values; expected "
                                        + std::to_string(plan_->distances.size() * inputs_.n_k * n_orders) + ")");
        }
        vec<f64> zero_host;
        if (resident_zero_weights.empty()) {
            zero_host = zero_displacement_weights(grid_);
        } else if (resident_zero_weights.size() != inputs_.n_k) {
            throw std::invalid_argument("resident zero-displacement weights must hold one value per k node");
        } else {
            zero_host.assign(resident_zero_weights.begin(), resident_zero_weights.end());
        }
        stage_timings_.moments_ms = host_elapsed_ms(moments_start);

        vec<i32> entry_mu, entry_l, entry_lp, tcal_offsets_host;
        i32      running = 0;
        for (usize mu = 0; mu <= lmax; ++mu) {
            tcal_offsets_host.push_back(running);
            const usize dimension = lmax - mu + 1;
            running += static_cast<i32>(dimension * dimension);
            for (usize l_local = 0; l_local < dimension; ++l_local) {
                for (usize lp_local = 0; lp_local < dimension; ++lp_local) {
                    entry_mu.push_back(static_cast<i32>(mu));
                    entry_l.push_back(static_cast<i32>(l_local));
                    entry_lp.push_back(static_cast<i32>(lp_local));
                }
            }
        }
        tcal_offsets_host.push_back(running);

        // Per-centre CSR transforms, concatenated.
        vec<i32> t_rows_host, t_cols_host;
        vec<f64> t_vals_host;
        for (const CenterTransform& transform : plan_->transforms) {
            transform_row_base_.push_back(t_rows_host.size());
            transform_entry_base_.push_back(t_cols_host.size());
            const auto base = static_cast<i32>(t_cols_host.size());
            for (const i32 offset : transform.row_offsets) {
                t_rows_host.push_back(base + offset);
            }
            t_cols_host.insert(t_cols_host.end(), transform.columns.begin(), transform.columns.end());
            t_vals_host.insert(t_vals_host.end(), transform.values.begin(), transform.values.end());
        }

        // ---- Memory plan -------------------------------------------------
        usize free_bytes = 0, total_bytes = 0;
        CUDAX_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        if (options_.device_memory_limit_bytes != 0) {
            free_bytes = std::min(free_bytes, options_.device_memory_limit_bytes);
        }
        const usize n_radial_values = static_cast<usize>(inputs_.component_value_offsets.back());
        if (resident_payload.size() != 0 && resident_payload.size() != n_radial_values) {
            throw std::invalid_argument("the resident payload holds " + std::to_string(resident_payload.size())
                                        + " values; the canonical layout has " + std::to_string(n_radial_values));
        }
        if (resident_payload.size() == 0 && (inputs_.radial == nullptr || !inputs_.radial->valid())) {
            throw std::runtime_error("the cache payload is not host-readable and no resident payload was supplied");
        }
        bool needs_records = false;
        for (const CenterTask& task : plan_->tasks) {
            needs_records = needs_records || !task.zero_displacement;
        }
        if (rotation_source_ == nullptr && needs_records && inputs_.rotations.empty()) {
            throw std::runtime_error("the cache holds no rotation records and no RotationRecordSource was supplied");
        }
        const bool upload_rotations = rotation_source_ == nullptr;
        const usize radial_bytes = n_radial_values * sizeof(f64);
        const usize static_bytes =
            (upload_rotations ? inputs_.rotations.size() : 0) * sizeof(double2) + inputs_.frame_columns.size() * sizeof(f64)
            + (inputs_.rotation_l_offsets.size() + inputs_.frame_column_offsets.size() + inputs_.harmonic_l.size()
               + inputs_.component_n_values.size() + inputs_.component_frame.size() + inputs_.component_signature.size()
               + inputs_.signature_offsets.size() + 5 * inputs_.channel_l_begin.size() + entry_mu.size() * 3
               + tcal_offsets_host.size() + inputs_.component_pair_ids.size()
               + inputs_.pair_component_ids.size() + inputs_.component_center_rows.size()
               + t_rows_host.size() + t_cols_host.size() + coefficient_inputs.mu_offsets.size()
               + inputs_.n_frames + 1) * sizeof(i32)
            + inputs_.component_value_offsets.size() * sizeof(i64)
            + (t_vals_host.size() + coefficient_inputs.values.size() + inputs_.n_k) * sizeof(f64);
        const usize moment_bytes    = (resident_moments.empty() ? moments_host_.size() : resident_moments.size()) * sizeof(f64);
        const usize operator_bytes  = inputs_.n_k * per_k * sizeof(f64);
        const usize composite_bytes = (plan_->max_task_frames + 1) * n_comp * sizeof(double2);
        const usize matrix_bytes = (plan_->max_matrix_values
                                    + kWorkspaceSets * (plan_->max_matrix_values + plan_->max_global_matrix_values
                                                        + std::max<usize>(1, [&] {
                                                              usize best = 0;
                                                              for (const CenterTask& task : plan_->tasks) {
                                                                  best = std::max(best, task.bra_global_count * task.ket_count);
                                                              }
                                                              return best;
                                                          }())))
                                   * sizeof(f64);
        const usize blas_bytes = kWorkspaceSets * options_.lt_workspace_bytes;
        const usize fixed_without_output = radial_bytes + static_bytes + moment_bytes + operator_bytes
                                           + composite_bytes + matrix_bytes + blas_bytes
                                           + options_.memory_margin_bytes;
        // Two stacked bra/ket sets (prep of one overlaps the GEMM of the other); the half-spectrum
        // stacked size 2*k*n_half also covers the D = 0 path's dense k*n_h real vectors.
        const usize side_max = std::max({plan_->max_bra_count, plan_->max_ket_count, plan_->max_zero_count});
        const auto  workspace_for = [&](usize k_chunk) {
            return kWorkspaceSets * 2 * stacked_values(side_max, k_chunk, n_half) * sizeof(f64);
        };
        // select_k_chunk never goes below min(16, n_k); a fixed k_chunk is what it is.
        const usize min_workspace_bytes = workspace_for(options_.k_chunk != 0 ? std::min(options_.k_chunk, inputs_.n_k)
                                                                              : std::min<usize>(16, inputs_.n_k));
        // The packed output: whole when it fits next to the smallest workspaces (unchanged
        // behaviour otherwise), else in chunks -- half of what the fixed buffers and those
        // workspaces leave holds one chunk, the rest feeds the bra/ket workspaces
        // (select_k_chunk below). run_chunked covers the tensor one chunk per pass.
        using Placement             = CudaContractionOptions::OutputPlacement;
        const usize full_bytes      = plan_->packed_size * sizeof(f64);
        const bool  fits_on_device  = fixed_without_output + full_bytes + min_workspace_bytes <= free_bytes;
        // Host accumulation needs the whole tensor in host memory (plus slack for the rest of
        // the process); auto-selected only when the device can't hold it.
        const bool  fits_on_host    = full_bytes <= available_host_memory_bytes() / 10 * 8;
        host_output_ = options_.output_chunk_values == 0
                       && (options_.output_placement == Placement::Host
                           || (options_.output_placement == Placement::Auto && !fits_on_device && fits_on_host));
        usize chunk_values = plan_->packed_size;
        if (options_.output_chunk_values != 0) {
            chunk_values = std::min(options_.output_chunk_values, plan_->packed_size);
        } else if (!host_output_ && !fits_on_device && fixed_without_output + min_workspace_bytes < free_bytes) {
            const usize spare = free_bytes - fixed_without_output;
            chunk_values = std::max<usize>(1, std::min(spare / 2, spare - min_workspace_bytes) / sizeof(f64));
        }
        chunk_values = std::max<usize>(chunk_values, 1);
        output_chunk_values_      = chunk_values;
        const usize output_bytes  = host_output_ ? 0 : chunk_values * sizeof(f64);
        const usize fixed         = fixed_without_output + output_bytes;
        if (fixed > free_bytes) {
            std::ostringstream message;
            message << "the canonical cache does not fit on this device: payload " << radial_bytes << " B, tables "
                    << static_bytes << " B, moments " << moment_bytes << " B, operator " << operator_bytes
                    << " B, composites " << composite_bytes << " B, output " << output_bytes << " B, matrices "
                    << matrix_bytes << " B, BLAS " << blas_bytes << " B, margin "
                    << options_.memory_margin_bytes << " B, free " << free_bytes << " B";
            throw std::runtime_error(message.str());
        }
        k_chunk_ = options_.k_chunk != 0
                       ? std::min(options_.k_chunk, inputs_.n_k)
                       : select_k_chunk(inputs_.n_k, n_half, side_max, side_max, (free_bytes - fixed) / kWorkspaceSets);
        const usize workspace_bytes = workspace_for(k_chunk_);
        if (fixed + workspace_bytes > free_bytes) {
            std::ostringstream message;
            message << "the contraction workspaces do not fit on this device: fixed " << fixed
                    << " B + workspaces " << workspace_bytes << " B > free " << free_bytes << " B";
            throw std::runtime_error(message.str());
        }
        memory_ = CudaMemoryReport{
            .total_bytes          = total_bytes,
            .free_before_bytes    = free_bytes,
            .radial_bytes         = radial_bytes,
            .static_bytes         = static_bytes,
            .moment_bytes         = moment_bytes,
            .operator_bytes       = operator_bytes,
            .composite_bytes      = composite_bytes,
            .output_bytes         = output_bytes,
            .output_chunks        = host_output_ ? 1 : (plan_->packed_size + chunk_values - 1) / chunk_values,
            .host_output          = host_output_,
            .workspace_bytes      = workspace_bytes + matrix_bytes,
            .fixed_bytes          = fixed_without_output,
            .min_workspace_bytes  = min_workspace_bytes,
            .blas_workspace_bytes = blas_bytes,
            .margin_bytes         = options_.memory_margin_bytes,
            .remaining_bytes      = free_bytes - fixed - workspace_bytes + options_.memory_margin_bytes,
            .k_chunk              = k_chunk_,
            .composite_in_shared  = composite_in_shared_,
        };

        // ---- Upload -------------------------------------------------------
        const auto upload_start = std::chrono::steady_clock::now();
        if (resident_payload.size() != 0) {
            // Generated on the device: adopted as is (its producer validated it).
            radial_ = std::move(resident_payload);
        } else {
            vec<f64> host(inputs_.radial->size());
            inputs_.radial->read_all(host);
            require_finite_values(host, 0, inputs_.component_value_offsets, inputs_.component_n_values);
            radial_ = upload(host);
        }
        if (upload_rotations) {
            rotations_ = DeviceBuf<double2>{inputs_.rotations.size()};
            if (!inputs_.rotations.empty()) {
                rotations_.copy_from_host(std::span<const double2>{
                    reinterpret_cast<const double2*>(inputs_.rotations.data()), inputs_.rotations.size()});
            }
        }
        rotation_offsets_        = upload(inputs_.rotation_l_offsets);
        frame_columns_           = upload(inputs_.frame_columns);
        frame_offsets_           = upload(inputs_.frame_column_offsets);
        harmonic_degree_         = upload(inputs_.half_degree); // half-spectrum degree table
        component_n_values_      = upload(inputs_.component_n_values);
        component_value_offsets_ = upload(inputs_.component_value_offsets);
        component_frame_         = upload(inputs_.component_frame);
        component_signature_     = upload(inputs_.component_signature);
        signature_offsets_       = upload(inputs_.signature_offsets);
        channel_order_           = upload(inputs_.channel_signed_order);
        channel_l_begin_         = upload(inputs_.channel_l_begin);
        channel_l_end_           = upload(inputs_.channel_l_end);
        channel_l_step_          = upload(inputs_.channel_l_step);
        channel_value_offset_    = upload(inputs_.channel_value_offset);
        moments_                 = resident_moments.empty() ? upload(moments_host_) : std::move(resident_moments);
        zero_weights_            = upload(zero_host);
        coeff_values_            = upload(std::span<const f64>{coefficient_inputs.values.data(), coefficient_inputs.values.size()});
        coeff_offsets_           = upload(coefficient_inputs.mu_offsets);
        entry_mu_                = upload(entry_mu);
        entry_l_                 = upload(entry_l);
        entry_lp_                = upload(entry_lp);
        tcal_mu_offsets_         = upload(tcal_offsets_host);
        transform_row_offsets_   = upload(t_rows_host);
        transform_columns_       = upload(t_cols_host);
        transform_values_        = upload(t_vals_host);
        component_owners_        = upload(inputs_.component_pair_ids);
        pair_component_ids_      = upload(inputs_.pair_component_ids);
        component_center_rows_   = upload(inputs_.component_center_rows);
        frame_slots_host_.assign(inputs_.n_frames + 1, -1);
        frame_slots_             = upload(frame_slots_host_);
        slot_frames_             = DeviceBuf<i32>{plan_->max_task_frames + 1};
        for (usize set = 0; set < 2; ++set) {
            frame_slots_pinned_[set] = cudax::PinnedBuf<i32>{inputs_.n_frames + 1};
            slot_frames_pinned_[set] = cudax::PinnedBuf<i32>{plan_->max_task_frames + 1};
        }
        composites_              = DeviceBuf<double2>{(plan_->max_task_frames + 1) * n_comp};
        tcal_                    = DeviceBuf<f64>{plan_->distances.size() == 0 ? 0 : inputs_.n_k * per_k};
        stage_timings_.upload_ms = host_elapsed_ms(upload_start);

        output_          = DeviceBuf<f64>{host_output_ ? 0 : output_chunk_values_};

        // Per task, a superset of the packed indices its scatter can write: an entry (p, q)
        // lands in row min(p, q), which lies between the smaller of the two sides' least
        // owners and the smaller of their greatest owners. Lets a chunked pass skip tasks.
        task_packed_ranges_.clear();
        task_packed_ranges_.reserve(plan_->tasks.size());
        for (const CenterTask& task : plan_->tasks) {
            const auto side = [&](usize begin, usize count) {
                i32 lo = std::numeric_limits<i32>::max(), hi = -1;
                for (usize c = begin; c < begin + count; ++c) {
                    lo = std::min(lo, inputs_.component_pair_ids[c]);
                    hi = std::max(hi, inputs_.component_pair_ids[c]);
                }
                return std::pair<i64, i64>{lo, hi};
            };
            const auto [bra_lo, bra_hi] = side(task.bra_global.begin, task.bra_global_count);
            const auto [ket_lo, ket_hi] = side(task.ket_global.begin, task.ket_global_count);
            const u64  n                = inputs_.n_pairs;
            const auto row_start        = [n](u64 r) { return r * (2 * n - r + 1) / 2; };
            if (bra_hi < 0 || ket_hi < 0) {
                task_packed_ranges_.emplace_back(1, 0); // touches nothing
                continue;
            }
            const u64 r_lo = static_cast<u64>(std::min(bra_lo, ket_lo));
            const u64 r_hi = static_cast<u64>(std::min(bra_hi, ket_hi));
            task_packed_ranges_.emplace_back(row_start(r_lo), row_start(r_hi) + (n - 1 - r_hi));
        }
        for (usize set = 0; set < kWorkspaceSets; ++set) {
            bra_workspace_[set] = DeviceBuf<f64>{stacked_values(side_max, k_chunk_, n_half)};
            ket_workspace_[set] = DeviceBuf<f64>{stacked_values(side_max, k_chunk_, n_half)};
            bra_workspace_[set].zero();
            ket_workspace_[set].zero();
        }
        matrix_scratch_  = DeviceBuf<f64>{plan_->max_matrix_values};
        usize tmp_values = 1;
        for (const CenterTask& task : plan_->tasks) {
            tmp_values = std::max(tmp_values, task.bra_global_count * task.ket_count);
        }
        for (usize set = 0; set < kWorkspaceSets; ++set) {
            matrix_[set]        = DeviceBuf<f64>{plan_->max_matrix_values};
            transform_tmp_[set] = DeviceBuf<f64>{tmp_values};
            global_matrix_[set] = DeviceBuf<f64>{plan_->max_global_matrix_values};
            if (host_output_) {
                host_matrix_[set] = cudax::PinnedBuf<f64>{plan_->max_global_matrix_values};
            }
        }
        host_threads_ = effective_hardware_threads();

        // ---- Register (and, on request, benchmark) every GEMM shape up front ----
        const auto plan_start = std::chrono::steady_clock::now();
        for (const CenterTask& task : plan_->tasks) {
            for (const auto& [key, a, b] : task_gemms(task)) {
                matmuls_.prepare(handles_, key, a, b, matrix_scratch_.data(), gemm_streams_[0].get(),
                                 options_.search_algorithms);
            }
        }
        CUDAX_CHECK(cudaStreamSynchronize(gemm_streams_[0].get()));
        stage_timings_.plan_ms = host_elapsed_ms(plan_start);
        memory_.h5_read_calls  = inputs_.radial != nullptr ? inputs_.radial->read_call_count() : 0;
        (void)n_orders;
    }

    CudaContraction::~CudaContraction() {
        (void)cudaStreamSynchronize(stream_.get());
        for (auto& stream : gemm_streams_) {
            (void)cudaStreamSynchronize(stream.get());
        }
    }

    void CudaContraction::synchronize_streams() {
        CUDAX_CHECK(cudaStreamSynchronize(stream_.get()));
        for (auto& stream : gemm_streams_) {
            CUDAX_CHECK(cudaStreamSynchronize(stream.get()));
        }
    }

    void CudaContraction::begin_unit(usize set) {
        if (set_used_[set]) {
            // The prep stream must not refill this set before the GEMM that read it finished.
            CUDAX_CHECK(cudaStreamWaitEvent(stream_.get(), gemm_done_[set].get(), 0));
        }
    }

    void CudaContraction::hand_over_unit(usize set) {
        CUDAX_CHECK(cudaEventRecord(prep_done_[set].get(), stream_.get()));
        CUDAX_CHECK(cudaStreamWaitEvent(gemm_streams_[set].get(), prep_done_[set].get(), 0));
    }

    void CudaContraction::finish_unit(usize set) {
        CUDAX_CHECK(cudaEventRecord(gemm_done_[set].get(), gemm_streams_[set].get()));
        set_used_[set] = true;
        if (!options_.pipeline) {
            // Serialized schedule: the next prep starts only after this GEMM has finished.
            CUDAX_CHECK(cudaStreamWaitEvent(stream_.get(), gemm_done_[set].get(), 0));
        }
    }

    std::set<usize> chunk_sizes_of(usize n_k, usize k_chunk) {
        std::set<usize> sizes;
        for (usize k_begin = 0; k_begin < n_k; k_begin += k_chunk) {
            sizes.insert(std::min(k_chunk, n_k - k_begin));
        }
        return sizes;
    }

    vec<CudaContraction::TaskGemm> CudaContraction::task_gemms(const CenterTask& task) const {
        const usize   n_h    = inputs_.n_harmonics;
        const usize   n_half = inputs_.n_half;
        vec<TaskGemm> gemms;
        for (const usize size : chunk_sizes_of(inputs_.n_k, k_chunk_)) {
            const usize rows = task.zero_displacement ? size * n_h : 2 * size * n_half;
            gemms.push_back(TaskGemm{
                .key = cuda::MatmulKey{.m = task.bra_count, .n = task.ket_count, .k = rows, .lda = rows,
                                       .ldb = rows, .ldc = task.bra_count},
                .a   = bra_workspace_[0].data(),
                .b   = ket_workspace_[0].data(),
            });
        }
        return gemms;
    }

    i32 CudaContraction::composite_slot(const CenterTask& task, i32 frame) const {
        if (frame < 0) {
            return 0;
        }
        const auto found = std::ranges::find(task.frames, frame);
        if (found == task.frames.end()) {
            throw std::logic_error("frame is not part of this task");
        }
        return static_cast<i32>(found - task.frames.begin()) + 1;
    }

    void CudaContraction::ensure_composites(const CenterTask& task, StageTimer& timer) {
        if (composite_task_ == &task) {
            return;
        }
        composite_task_ = &task;
        const usize n_slots = task.frames.size() + 1;
        vec<i32> slot_frames(n_slots, -1);
        std::fill(frame_slots_host_.begin(), frame_slots_host_.end(), -1);
        frame_slots_host_[0] = 0; // global frame -> slot 0
        for (usize i = 0; i < task.frames.size(); ++i) {
            slot_frames[i + 1] = task.frames[i];
            frame_slots_host_[static_cast<usize>(task.frames[i]) + 1] = static_cast<i32>(i + 1);
        }
        // Stage both small tables through pinned memory and copy them on the
        // prep stream (ordered after the previous task's rotations, which
        // still read frame_slots_). The pinned pair alternates; before a pair
        // is refilled the host waits for the copy issued two tasks ago.
        const usize pair = composite_counter_++ % 2;
        if (composite_counter_ > 2) {
            CUDAX_CHECK(cudaEventSynchronize(tables_copied_[pair].get()));
        }
        std::copy(slot_frames.begin(), slot_frames.end(), slot_frames_pinned_[pair].data());
        std::copy(frame_slots_host_.begin(), frame_slots_host_.end(), frame_slots_pinned_[pair].data());
        CUDAX_CHECK(cudaMemcpyAsync(slot_frames_.data(), slot_frames_pinned_[pair].data(), n_slots * sizeof(i32),
                                    cudaMemcpyHostToDevice, stream_.get()));
        CUDAX_CHECK(cudaMemcpyAsync(frame_slots_.data(), frame_slots_pinned_[pair].data(),
                                    frame_slots_host_.size() * sizeof(i32), cudaMemcpyHostToDevice, stream_.get()));
        CUDAX_CHECK(cudaEventRecord(tables_copied_[pair].get(), stream_.get()));
        // The task's directed record: from the resident table, or generated on
        // the prep stream right here (the composite kernel below consumes it in
        // stream order; a source may reuse its buffer on the next call).
        const double2* g_record =
            rotation_source_ != nullptr
                ? rotation_source_->record(task.bra_center, task.ket_center, stream_.get())
                : rotations_.data() + static_cast<usize>(task.rotation_id) * inputs_.n_rotation_values;
        timer.time(options_.profile, stream_.get(), stage_timings_.composite_ms, [&] {
            cuda::launch_composite(
                cuda::CompositeParams{
                    .g_record         = g_record,
                    .g_degree_offsets = rotation_offsets_.data(),
                    .frame_columns    = frame_columns_.data(),
                    .frame_offsets    = frame_offsets_.data(),
                    .n_frame_values   = inputs_.n_frame_values,
                    .slot_frames      = slot_frames_.data(),
                    .n_slots          = n_slots,
                    .lmax             = inputs_.lmax,
                    .m_max            = inputs_.m_max,
                    .out              = composites_.data(),
                },
                stream_.get());
        });
    }

    void CudaContraction::ensure_operator(const CenterTask& task, StageTimer& timer) {
        if (task.zero_displacement || static_cast<i64>(task.distance_id) == tcal_distance_) {
            return;
        }
        const usize per_k    = tau_values_per_k(inputs_.lmax);
        const usize n_orders = 2 * inputs_.lmax + 1;
        timer.time(options_.profile, stream_.get(), stage_timings_.operator_ms, [&] {
            cuda::launch_operator(
                cuda::OperatorParams{
                    .moments          = moments_.data() + task.distance_id * inputs_.n_k * n_orders,
                    .coefficients     = coeff_values_.data(),
                    .coeff_mu_offsets = coeff_offsets_.data(),
                    .entry_mu         = entry_mu_.data(),
                    .entry_l          = entry_l_.data(),
                    .entry_lp         = entry_lp_.data(),
                    .per_k            = per_k,
                    .n_k              = inputs_.n_k,
                    .lmax             = inputs_.lmax,
                    .n_orders         = n_orders,
                    .tcal             = tcal_.data(),
                },
                stream_.get());
        });
        tcal_distance_ = static_cast<i64>(task.distance_id);
    }

    cuda::RotateParams CudaContraction::rotate_params(const CenterTask& task, bool ket_side, usize k_begin,
                                                      usize k_count, f64* out) const {
        const IndexRange components = ket_side ? task.ket_components : task.bra_components;
        return cuda::RotateParams{
            .tables = cuda::ChannelTables{
                .radial                  = radial_.data(),
                .component_n_values      = component_n_values_.data(),
                .component_value_offsets = component_value_offsets_.data(),
                .component_frame         = component_frame_.data(),
                .component_signature     = component_signature_.data(),
                .signature_offsets       = signature_offsets_.data(),
                .channel_order           = channel_order_.data(),
                .channel_l_begin         = channel_l_begin_.data(),
                .channel_l_end           = channel_l_end_.data(),
                .channel_l_step          = channel_l_step_.data(),
                .channel_value_offset    = channel_value_offset_.data(),
            },
            .n_k              = inputs_.n_k,
            .n_h              = inputs_.n_half, // half spectrum (rotate/couple outputs)
            .component_begin  = components.begin,
            .component_count  = components.size(),
            .composites       = composites_.data(),
            .frame_slots      = frame_slots_.data(),
            .composite_values = composite_values(inputs_.lmax, inputs_.m_max),
            .lmax             = inputs_.lmax,
            .m_max            = inputs_.m_max,
            .harmonic_degree  = harmonic_degree_.data(),
            .k_begin          = k_begin,
            .k_count          = k_count,
            .k_tile           = rotate_k_tile_,
            .composite_in_shared = composite_in_shared_,
            .out              = out,
        };
    }

    void CudaContraction::run_task(const CenterTask& task, usize task_index, StageTimer& timer) {
        const usize n_h     = inputs_.n_harmonics; // dense real, D = 0 path
        const usize n_half  = inputs_.n_half;      // complex half spectrum
        const bool  profile = options_.profile;
        const cuda::ChannelTables tables = rotate_params(task, false, 0, 1, nullptr).tables;
        const usize        set         = task_index % kWorkspaceSets;
        const cudaStream_t gemm_stream = gemm_streams_[set].get();
        f64* const         matrix      = matrix_[set].data();

        if (task.zero_displacement) {
            for (usize k_begin = 0; k_begin < inputs_.n_k; k_begin += k_chunk_) {
                const usize k_count = std::min(k_chunk_, inputs_.n_k - k_begin);
                begin_unit(set);
                f64* bra = bra_workspace_[set].data();
                f64* ket = ket_workspace_[set].data();
                timer.time(profile, stream_.get(), stage_timings_.rotate_ms, [&] {
                    cuda::launch_reconstruct(
                        cuda::ReconstructParams{
                            .tables = tables, .n_k = inputs_.n_k, .n_h = n_h,
                            .component_begin = task.bra_components.begin, .component_count = task.bra_count,
                            .frame_columns = frame_columns_.data(), .frame_offsets = frame_offsets_.data(),
                            .n_frame_values = inputs_.n_frame_values, .m_max = inputs_.m_max,
                            .weights = nullptr, .k_begin = k_begin, .k_count = k_count,
                            .out = bra},
                        rotate_block_, stream_.get());
                    cuda::launch_reconstruct(
                        cuda::ReconstructParams{
                            .tables = tables, .n_k = inputs_.n_k, .n_h = n_h,
                            .component_begin = task.ket_components.begin, .component_count = task.ket_count,
                            .frame_columns = frame_columns_.data(), .frame_offsets = frame_offsets_.data(),
                            .n_frame_values = inputs_.n_frame_values, .m_max = inputs_.m_max,
                            .weights = zero_weights_.data(), .k_begin = k_begin, .k_count = k_count,
                            .out = ket},
                        rotate_block_, stream_.get());
                });
                hand_over_unit(set);
                const usize rows = k_count * n_h;
                const cuda::MatmulKey key{.m = task.bra_count, .n = task.ket_count, .k = rows, .lda = rows,
                                          .ldb = rows, .ldc = task.bra_count};
                timer.time(profile, gemm_stream, stage_timings_.gemm_ms, [&] {
                    matmuls_.execute(handles_, key, kContractionOutsideFactor, bra, ket,
                                     k_begin == 0 ? 0.0 : 1.0, matrix, gemm_stream, set);
                });
                finish_unit(set);
            }
        } else {
            ensure_composites(task, timer);
            ensure_operator(task, timer);
            for (usize k_begin = 0; k_begin < inputs_.n_k; k_begin += k_chunk_) {
                const usize k_count = std::min(k_chunk_, inputs_.n_k - k_begin);
                begin_unit(set);
                f64* bra = bra_workspace_[set].data();
                f64* ket = ket_workspace_[set].data();
                timer.time(profile, stream_.get(), stage_timings_.rotate_ms, [&] {
                    cuda::launch_rotate(rotate_params(task, false, k_begin, k_count, bra), rotate_block_, stream_.get());
                });
                timer.time(profile, stream_.get(), stage_timings_.couple_ms, [&] {
                    cuda::launch_couple(
                        cuda::CoupleParams{
                            .base            = rotate_params(task, true, k_begin, k_count, ket),
                            .tcal            = tcal_.data(),
                            .per_k           = tau_values_per_k(inputs_.lmax),
                            .tcal_mu_offsets = tcal_mu_offsets_.data(),
                        },
                        couple_block_, stream_.get());
                });
                hand_over_unit(set);
                const usize rows = 2 * k_count * n_half;
                const cuda::MatmulKey key{.m = task.bra_count, .n = task.ket_count, .k = rows, .lda = rows,
                                          .ldb = rows, .ldc = task.bra_count};
                timer.time(profile, gemm_stream, stage_timings_.gemm_ms, [&] {
                    matmuls_.execute(handles_, key, kContractionOutsideFactor, bra, ket,
                                     k_begin == 0 ? 0.0 : 1.0, matrix, gemm_stream, set);
                });
                finish_unit(set);
            }
        }

        // ---- canonical -> global transform (the set's GEMM stream owns its matrices) ----
        timer.time(profile, gemm_stream, stage_timings_.transform_ms, [&] {
            const usize bra = task.bra_center;
            const usize ket = task.ket_center;
            cuda::launch_transform(
                cuda::TransformParams{
                    .row_offsets = transform_row_offsets_.data() + transform_row_base_[bra],
                    .columns     = transform_columns_.data(),
                    .values      = transform_values_.data(),
                    .n_rows      = task.bra_global_count,
                    .n_other     = task.ket_count,
                    .in          = matrix,
                    .in_ld       = task.bra_count,
                    .out         = transform_tmp_[set].data(),
                    .out_ld      = task.bra_global_count,
                    .left        = true,
                },
                gemm_stream);
            cuda::launch_transform(
                cuda::TransformParams{
                    .row_offsets = transform_row_offsets_.data() + transform_row_base_[ket],
                    .columns     = transform_columns_.data(),
                    .values      = transform_values_.data(),
                    .n_rows      = task.ket_global_count,
                    .n_other     = task.bra_global_count,
                    .in          = transform_tmp_[set].data(),
                    .in_ld       = task.bra_global_count,
                    .out         = global_matrix_[set].data(),
                    .out_ld      = task.bra_global_count,
                    .left        = false,
                },
                gemm_stream);
        });

        // ---- host accumulation: copy the global matrix back, scatter it on a host pool ----
        if (host_output_) {
            if (host_scatter_done_[set].valid()) {
                host_scatter_done_[set].get(); // this set's pinned copy has been scattered (rethrows)
            }
            const usize entries = task.bra_global_count * task.ket_global_count;
            CUDAX_CHECK(cudaMemcpyAsync(host_matrix_[set].data(), global_matrix_[set].data(), entries * sizeof(f64),
                                        cudaMemcpyDeviceToHost, gemm_stream));
            CUDAX_CHECK(cudaEventRecord(host_matrix_ready_[set].get(), gemm_stream));
            const std::shared_future<void> previous = last_host_scatter_;
            last_host_scatter_ =
                std::async(std::launch::async, [this, &task, set, previous] {
                    if (previous.valid()) {
                        previous.get(); // task order: each entry's terms accumulate as on the device
                    }
                    CUDAX_CHECK(cudaEventSynchronize(host_matrix_ready_[set].get()));
                    const ScatterTables tables  = inputs_.scatter_tables();
                    const f64* const    matrix  = host_matrix_[set].data();
                    f64* const          output  = host_target_;
                    const usize         columns = task.ket_global_count;
                    const usize         threads = std::max<usize>(1, std::min(host_threads_, columns));
                    std::vector<std::thread> pool;
                    pool.reserve(threads);
                    for (usize t = 0; t < threads; ++t) {
                        // Interleaved columns: the same-centre triangle's cost grows with b.
                        pool.emplace_back([&, t] {
                            for (usize b = t; b < columns; b += threads) {
                                scatter_task_matrix_columns(tables, task, matrix, output, b, b + 1);
                            }
                        });
                    }
                    for (std::thread& thread : pool) {
                        thread.join();
                    }
                }).share();
            host_scatter_done_[set] = last_host_scatter_;
            return;
        }

        // ---- scatter, ordered after the previous task's scatter (task-order accumulation) ----
        if (scatter_pending_) {
            CUDAX_CHECK(cudaStreamWaitEvent(gemm_stream, scatter_done_.get(), 0));
        }
        timer.time(profile, gemm_stream, stage_timings_.scatter_ms, [&] {
            cuda::launch_scatter(
                cuda::ScatterParams{
                    .bra_owners            = component_owners_.data() + task.bra_global.begin,
                    .ket_owners            = component_owners_.data() + task.ket_global.begin,
                    .pair_component_ids    = pair_component_ids_.data(),
                    .component_center_rows = component_center_rows_.data(),
                    .bra_begin             = task.bra_global.begin,
                    .ket_begin             = task.ket_global.begin,
                    .bra_center            = static_cast<i32>(task.bra_center),
                    .ket_center            = static_cast<i32>(task.ket_center),
                    .bra_count             = task.bra_global_count,
                    .ket_count             = task.ket_global_count,
                    .n_pairs               = inputs_.n_pairs,
                    .same_center           = task.same_center(),
                    .matrix                = global_matrix_[set].data(),
                    .output                = output_.data(),
                    .output_begin          = output_begin_,
                    .output_end            = output_end_,
                },
                gemm_stream);
        });
        CUDAX_CHECK(cudaEventRecord(scatter_done_.get(), gemm_stream));
        scatter_pending_ = true;
    }

    void CudaContraction::run(span<f64> packed_output) {
        if (packed_output.size() != plan_->packed_size) {
            throw std::invalid_argument("packed output span has the wrong size");
        }
        if (host_output_) {
            run_host(packed_output.data());
            return;
        }
        run_chunked([&](usize offset, span<const f64> values) {
            std::copy(values.begin(), values.end(), packed_output.begin() + static_cast<std::ptrdiff_t>(offset));
        });
    }

    void CudaContraction::run_host(f64* target) {
        const auto start = std::chrono::steady_clock::now();
        stage_timings_.composite_ms = stage_timings_.operator_ms = stage_timings_.rotate_ms =
            stage_timings_.couple_ms = stage_timings_.gemm_ms = stage_timings_.transform_ms =
                stage_timings_.scatter_ms = 0.0;
        std::fill(target, target + plan_->packed_size, 0.0);
        host_target_ = target;
        synchronize_streams();
        composite_task_  = nullptr;
        tcal_distance_   = -1;
        set_used_        = {false, false};
        scatter_pending_ = false;
        last_host_scatter_ = {};
        host_scatter_done_ = {};
        StageTimer timer;
        auto       last_report = start;
        const usize n_tasks = plan_->tasks.size();
        try {
            for (usize index = 0; index < n_tasks; ++index) {
                run_task(plan_->tasks[index], index, timer);
                if (options_.progress) {
                    const auto now = std::chrono::steady_clock::now();
                    if (std::chrono::duration<f64>(now - last_report).count() >= 5.0) {
                        std::fprintf(stderr, "progress: %zu/%zu tasks, %.0f s elapsed\n", index + 1, n_tasks,
                                     host_elapsed_ms(start) / 1e3);
                        last_report = now;
                    }
                }
            }
            synchronize_streams();
            if (last_host_scatter_.valid()) {
                last_host_scatter_.get();
            }
        } catch (...) {
            // Never leave a scatter job running against the caller's buffer.
            for (auto& job : host_scatter_done_) {
                if (job.valid()) {
                    job.wait();
                }
            }
            if (last_host_scatter_.valid()) {
                last_host_scatter_.wait();
            }
            host_target_ = nullptr;
            throw;
        }
        host_target_       = nullptr;
        last_host_scatter_ = {};
        host_scatter_done_ = {};
        stage_timings_.total_ms = host_elapsed_ms(start);
    }

    void CudaContraction::run_chunked(const ChunkSink& sink) {
        if (host_output_) {
            vec<f64> host(plan_->packed_size);
            run_host(host.data());
            constexpr usize kSlice = usize{1} << 27; // 1 GiB handed to the sink at a time
            for (usize offset = 0; offset < host.size(); offset += kSlice) {
                sink(offset, span<const f64>{host.data() + offset, std::min(kSlice, host.size() - offset)});
            }
            return;
        }
        const auto start = std::chrono::steady_clock::now();
        stage_timings_.composite_ms = stage_timings_.operator_ms = stage_timings_.rotate_ms =
            stage_timings_.couple_ms = stage_timings_.gemm_ms = stage_timings_.transform_ms =
                stage_timings_.scatter_ms = 0.0;
        const usize n_chunks = (plan_->packed_size + output_chunk_values_ - 1) / output_chunk_values_;
        const usize n_tasks  = plan_->tasks.size();
        vec<f64>    host(output_chunk_values_);
        StageTimer  timer;
        auto        last_report = start;
        for (usize chunk = 0; chunk < n_chunks; ++chunk) {
            output_begin_ = static_cast<u64>(chunk) * output_chunk_values_;
            output_end_   = std::min<u64>(output_begin_ + output_chunk_values_, plan_->packed_size);
            synchronize_streams();
            output_.zero();
            composite_task_  = nullptr;
            tcal_distance_   = -1;
            set_used_        = {false, false};
            scatter_pending_ = false;
            for (usize index = 0; index < n_tasks; ++index) {
                const auto [first, last] = task_packed_ranges_[index];
                if (n_chunks == 1 || (first < output_end_ && last >= output_begin_)) {
                    run_task(plan_->tasks[index], index, timer);
                }
                if (options_.progress) {
                    const auto now = std::chrono::steady_clock::now();
                    if (std::chrono::duration<f64>(now - last_report).count() >= 5.0) {
                        std::fprintf(stderr, "progress: %zu/%zu tasks, %.0f s elapsed\n", chunk * n_tasks + index + 1,
                                     n_chunks * n_tasks, host_elapsed_ms(start) / 1e3);
                        last_report = now;
                    }
                }
            }
            synchronize_streams();
            if (options_.device_chunk_hook) {
                options_.device_chunk_hook(static_cast<usize>(output_begin_), output_.data(),
                                           static_cast<usize>(output_end_ - output_begin_));
            }
            output_.copy_to_host(std::span<f64>{host.data(), host.size()});
            sink(static_cast<usize>(output_begin_),
                 span<const f64>{host.data(), static_cast<usize>(output_end_ - output_begin_)});
        }
        stage_timings_.total_ms = host_elapsed_ms(start);
    }

    std::vector<std::string> CudaContraction::matmul_algorithms() const {
        return matmuls_.descriptions();
    }

    // ---- Validation surface ------------------------------------------------

    vec<c128> CudaContraction::composite_debug(usize task_index, i32 frame) {
        const CenterTask& task = plan_->tasks.at(task_index);
        if (task.zero_displacement) {
            throw std::invalid_argument("zero-displacement tasks have no composite");
        }
        StageTimer timer;
        ensure_composites(task, timer);
        CUDAX_CHECK(cudaStreamSynchronize(stream_.get()));
        const usize n_comp = composite_values(inputs_.lmax, inputs_.m_max);
        const i32   slot   = composite_slot(task, frame);
        vec<c128>   host(n_comp);
        CUDAX_CHECK(cudaMemcpy(host.data(), composites_.data() + static_cast<usize>(slot) * n_comp,
                               n_comp * sizeof(double2), cudaMemcpyDeviceToHost));
        return host;
    }

    vec<f64> CudaContraction::operator_debug(usize task_index) {
        const CenterTask& task = plan_->tasks.at(task_index);
        if (task.zero_displacement) {
            throw std::invalid_argument("zero-displacement tasks have no effective operator");
        }
        StageTimer timer;
        ensure_operator(task, timer);
        CUDAX_CHECK(cudaStreamSynchronize(stream_.get()));
        vec<f64> host(tcal_.size());
        tcal_.copy_to_host(std::span<f64>{host});
        return host;
    }

    vec<f64> CudaContraction::rotate_debug(usize task_index, bool ket_side, usize k_begin, usize k_count) {
        const CenterTask& task = plan_->tasks.at(task_index);
        if (task.zero_displacement) {
            throw std::invalid_argument("zero-displacement tasks have no rotation stage");
        }
        StageTimer timer;
        synchronize_streams();
        ensure_composites(task, timer);
        DeviceBuf<f64>& workspace = ket_side ? ket_workspace_[0] : bra_workspace_[0];
        cuda::launch_rotate(rotate_params(task, ket_side, k_begin, k_count, workspace.data()), rotate_block_, stream_.get());
        CUDAX_CHECK(cudaStreamSynchronize(stream_.get()));
        const IndexRange components = ket_side ? task.ket_components : task.bra_components;
        vec<f64> host(stacked_values(components.size(), k_count, inputs_.n_half));
        CUDAX_CHECK(cudaMemcpy(host.data(), workspace.data(), host.size() * sizeof(f64), cudaMemcpyDeviceToHost));
        return host;
    }

    vec<f64> CudaContraction::couple_debug(usize task_index, usize k_begin, usize k_count) {
        const CenterTask& task = plan_->tasks.at(task_index);
        if (task.zero_displacement) {
            throw std::invalid_argument("zero-displacement tasks have no coupling stage");
        }
        StageTimer timer;
        synchronize_streams();
        ensure_composites(task, timer);
        ensure_operator(task, timer);
        cuda::launch_couple(
            cuda::CoupleParams{
                .base            = rotate_params(task, true, k_begin, k_count, ket_workspace_[0].data()),
                .tcal            = tcal_.data(),
                .per_k           = tau_values_per_k(inputs_.lmax),
                .tcal_mu_offsets = tcal_mu_offsets_.data(),
            },
            couple_block_, stream_.get());
        CUDAX_CHECK(cudaStreamSynchronize(stream_.get()));
        vec<f64> host(stacked_values(task.ket_count, k_count, inputs_.n_half));
        CUDAX_CHECK(cudaMemcpy(host.data(), ket_workspace_[0].data(), host.size() * sizeof(f64), cudaMemcpyDeviceToHost));
        return host;
    }

    vec<f64> CudaContraction::reconstruct_debug(usize task_index, bool ket_side, usize k_begin, usize k_count,
                                                bool weighted) {
        const CenterTask& task = plan_->tasks.at(task_index);
        const IndexRange components = ket_side ? task.ket_components : task.bra_components;
        const cuda::ChannelTables tables = rotate_params(task, false, 0, 1, nullptr).tables;
        synchronize_streams();
        cuda::launch_reconstruct(
            cuda::ReconstructParams{
                .tables = tables, .n_k = inputs_.n_k, .n_h = inputs_.n_harmonics,
                .component_begin = components.begin, .component_count = components.size(),
                .frame_columns = frame_columns_.data(), .frame_offsets = frame_offsets_.data(),
                .n_frame_values = inputs_.n_frame_values, .m_max = inputs_.m_max,
                .weights = weighted ? zero_weights_.data() : nullptr, .k_begin = k_begin, .k_count = k_count,
                .out = bra_workspace_[0].data()},
            rotate_block_, stream_.get());
        CUDAX_CHECK(cudaStreamSynchronize(stream_.get()));
        vec<f64> host(components.size() * k_count * inputs_.n_harmonics);
        CUDAX_CHECK(cudaMemcpy(host.data(), bra_workspace_[0].data(), host.size() * sizeof(f64), cudaMemcpyDeviceToHost));
        return host;
    }

    vec<f64> CudaContraction::compute_task_matrix(usize task_index) {
        const CenterTask& task = plan_->tasks.at(task_index);
        StageTimer        timer;
        synchronize_streams();
        run_task(task, task_index, timer);
        synchronize_streams();
        vec<f64> host(task.bra_count * task.ket_count);
        CUDAX_CHECK(cudaMemcpy(host.data(), matrix_[task_index % kWorkspaceSets].data(), host.size() * sizeof(f64),
                               cudaMemcpyDeviceToHost));
        return host;
    }

    vec<f64> CudaContraction::transformed_task_matrix(usize task_index) {
        const CenterTask& task = plan_->tasks.at(task_index);
        StageTimer        timer;
        synchronize_streams();
        run_task(task, task_index, timer);
        synchronize_streams();
        vec<f64> host(task.bra_global_count * task.ket_global_count);
        CUDAX_CHECK(cudaMemcpy(host.data(), global_matrix_[task_index % kWorkspaceSets].data(),
                               host.size() * sizeof(f64), cudaMemcpyDeviceToHost));
        return host;
    }

} // namespace fourier_sto

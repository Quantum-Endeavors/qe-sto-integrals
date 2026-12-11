#include "fourier_sto/cuda/kernels.cuh"

#include "cudax/check.cuh"

#include <stdexcept>

namespace fourier_sto::cuda {

    namespace {

        __device__ inline usize composite_offset(usize degree, usize m_max) {
            return degree * degree * (2 * m_max + 1);
        }

        /**
         * One thread per (slot, degree-block entry). Gamma_L[m][M'] =
         * sum_{m''} G_L[m][m''] R_L[f][m''][M']; slot 0 (global frame) copies
         * the |M'| <= min(L, m_max) columns of G. Entries with |M'| > L are 0.
         */
        __global__ void composite_kernel(CompositeParams p) {
            const usize values = composite_offset(p.lmax + 1, p.m_max);
            const usize total  = p.n_slots * values;
            const usize width  = 2 * p.m_max + 1;
            for (usize index = blockIdx.x * u64{blockDim.x} + threadIdx.x; index < total;
                 index += u64{gridDim.x} * blockDim.x) {
                const usize slot  = index / values;
                const usize local = index % values;
                // Recover the degree from local (blocks of (2L+1) width).
                usize degree = 0;
                while (composite_offset(degree + 1, p.m_max) <= local) {
                    ++degree;
                }
                const usize in_block = local - composite_offset(degree, p.m_max);
                const usize row      = in_block / width; // m + L
                const usize column   = in_block % width; // M' + m_max
                const i32   m_prime  = static_cast<i32>(column) - static_cast<i32>(p.m_max);
                const usize g_width  = 2 * degree + 1;
                double2     result   = make_double2(0.0, 0.0);
                if (m_prime >= -static_cast<i32>(degree) && m_prime <= static_cast<i32>(degree)) {
                    const double2* g_block = p.g_record + static_cast<usize>(p.g_degree_offsets[degree]);
                    const i32 frame = p.slot_frames[slot];
                    if (frame < 0) {
                        result = g_block[row * g_width + static_cast<usize>(m_prime + static_cast<i32>(degree))];
                    } else {
                        const f64* columns = p.frame_columns + static_cast<usize>(frame) * p.n_frame_values
                                             + static_cast<usize>(p.frame_offsets[degree]);
                        for (usize source = 0; source < g_width; ++source) {
                            const double2 g = g_block[row * g_width + source];
                            const f64     r = columns[source * width + column];
                            result.x += g.x * r;
                            result.y += g.y * r;
                        }
                    }
                }
                p.out[index] = result;
            }
        }

        /**
         * Sparse rotation of one (component, k) into re/im vectors over the
         * half spectrum m >= 0 (n_h = (lmax+1)(lmax+2)/2 entries, index
         * L(L+1)/2 + m; contraction_plan.hpp explains why m < 0 is never
         * formed) in shared memory. Channels are the outer loop (<= 2);
         * inside, one thread per output (L, m) whose degree the channel
         * retains. Every output h is owned by thread h % blockDim.x in the
         * zeroing pass and in every channel pass, so the accumulation needs
         * no synchronization and no atomics: a thread only ever touches its
         * own outputs. The degree step is 1 (two-centre) or 2 (same-centre
         * parity), so the membership test needs no division.
         */
        __device__ inline void rotate_into(const RotateParams& p, usize component, usize k,
                                           const double2* composite, f64* out_re, f64* out_im) {
            const usize width     = 2 * p.m_max + 1;
            const usize n_values  = static_cast<usize>(p.tables.component_n_values[component]);
            const f64*  row       = p.tables.radial + p.tables.component_value_offsets[component] + k * n_values;
            const usize signature = static_cast<usize>(p.tables.component_signature[component]);
            const i32   ch_begin  = p.tables.signature_offsets[signature];
            const i32   ch_end    = p.tables.signature_offsets[signature + 1];
            for (unsigned h = threadIdx.x; h < p.n_h; h += blockDim.x) {
                out_re[h] = 0.0;
                out_im[h] = 0.0;
            }
            for (i32 channel = ch_begin; channel < ch_end; ++channel) {
                const i32      l_begin = p.tables.channel_l_begin[channel];
                const i32      l_end   = p.tables.channel_l_end[channel];
                const bool     parity  = p.tables.channel_l_step[channel] == 2;
                const i32      v_off   = p.tables.channel_value_offset[channel];
                const usize    column  = static_cast<usize>(p.tables.channel_order[channel] + static_cast<i32>(p.m_max));
                const unsigned h_begin = static_cast<unsigned>(l_begin) * static_cast<unsigned>(l_begin + 1) / 2;
                const unsigned h_end   = static_cast<unsigned>(l_end + 1) * static_cast<unsigned>(l_end + 2) / 2;
                // First output >= h_begin owned by this thread (h == threadIdx.x mod blockDim.x).
                const unsigned first   = h_begin + (threadIdx.x + blockDim.x - h_begin % blockDim.x) % blockDim.x;
                for (unsigned h = first; h < h_end; h += blockDim.x) {
                    const i32 degree = p.harmonic_degree[h];
                    const i32 offset = degree - l_begin;
                    if (parity && (offset & 1)) {
                        continue;
                    }
                    const usize   base  = static_cast<usize>(degree) * static_cast<usize>(degree + 1) / 2;
                    const usize   m     = h - base; // >= 0
                    const f64     value = row[v_off + (parity ? offset >> 1 : offset)];
                    const double2 g     = composite[composite_offset(static_cast<usize>(degree), p.m_max)
                                                    + (m + static_cast<usize>(degree)) * width + column];
                    out_re[h] += g.x * value;
                    out_im[h] += g.y * value;
                }
            }
            __syncthreads();
        }

        /**
         * One block per (component, k-tile): the frame's composite columns are
         * staged once into shared memory and reused for k_tile nodes; each
         * node's dense stacked vector is produced by rotate_into and written
         * coalesced.
         */
        __global__ void rotate_kernel(RotateParams p) {
            extern __shared__ f64 shared[];
            const usize staged    = p.composite_in_shared ? 2 * p.composite_values : 0;
            f64*     u_re         = shared + staged;
            f64*     u_im         = u_re + p.n_h;

            const usize local     = blockIdx.y;
            const usize component = p.component_begin + local;
            const i32   frame     = p.tables.component_frame[component];
            const i32   slot      = p.frame_slots[frame + 1];
            const double2* source = p.composites + static_cast<usize>(slot) * p.composite_values;
            const double2* composite = source;
            if (p.composite_in_shared) {
                double2* staging = reinterpret_cast<double2*>(shared);
                for (unsigned i = threadIdx.x; i < p.composite_values; i += blockDim.x) {
                    staging[i] = source[i];
                }
                composite = staging;
            }
            __syncthreads();

            const usize tile_begin = static_cast<usize>(blockIdx.x) * static_cast<usize>(p.k_tile);
            const usize tile_end   = min(tile_begin + static_cast<usize>(p.k_tile), p.k_count);
            for (usize k_local = tile_begin; k_local < tile_end; ++k_local) {
                rotate_into(p, component, p.k_begin + k_local, composite, u_re, u_im);
                f64* out_re = p.out + local * (2 * p.k_count * p.n_h) + k_local * p.n_h;
                f64* out_im = out_re + p.k_count * p.n_h;
                for (unsigned h = threadIdx.x; h < p.n_h; h += blockDim.x) {
                    out_re[h] = u_re[h];
                    out_im[h] = u_im[h];
                }
                __syncthreads();
            }
        }

        /**
         * One block per (component, k node): sparse rotation into shared
         * memory, then one thread per output harmonic sweeps the
         * row-contiguous effective-operator line of its |m| block, applying
         * i^(l+l') as sign/swap arithmetic (details below).
         */
        __global__ void couple_kernel(CoupleParams p) {
            extern __shared__ f64 shared[];
            const usize staged    = p.base.composite_in_shared ? 2 * p.base.composite_values : 0;
            f64*     u_re         = shared + staged;
            f64*     u_im         = u_re + p.base.n_h;

            const usize k_local   = blockIdx.x;
            const usize local     = blockIdx.y;
            const usize component = p.base.component_begin + local;
            const i32   frame     = p.base.tables.component_frame[component];
            const i32   slot      = p.base.frame_slots[frame + 1];
            const double2* source = p.base.composites + static_cast<usize>(slot) * p.base.composite_values;
            const double2* composite = source;
            if (p.base.composite_in_shared) {
                double2* staging = reinterpret_cast<double2*>(shared);
                for (unsigned i = threadIdx.x; i < p.base.composite_values; i += blockDim.x) {
                    staging[i] = source[i];
                }
                composite = staging;
            }
            __syncthreads();
            rotate_into(p.base, component, p.base.k_begin + k_local, composite, u_re, u_im);

            const f64* tcal_row = p.tcal + (p.base.k_begin + k_local) * p.per_k;
            f64* out_re = p.base.out + local * (2 * p.base.k_count * p.base.n_h) + k_local * p.base.n_h;
            f64* out_im = out_re + p.base.k_count * p.base.n_h;

            /*
             * One thread per output harmonic h = (degree, m >= 0) of the half
             * spectrum: m selects the effective-operator block, and the thread
             * sweeps the row-contiguous operator line over the source degrees,
             * applying i^(degree + source) as sign/swap arithmetic. The m < 0
             * partner is the complex conjugate of this output, so m > 0
             * outputs carry the factor 2 of the contraction. Adjacent threads
             * share operator lines, so the loads coalesce/broadcast, and every
             * thread's loop is independent (no reductions).
             */
            for (unsigned h = threadIdx.x; h < p.base.n_h; h += blockDim.x) {
                const i32   degree = p.base.harmonic_degree[h];
                const usize base   = static_cast<usize>(degree) * static_cast<usize>(degree + 1) / 2;
                const usize mu     = h - base;
                const usize dimension = p.base.lmax - mu + 1;
                const f64* line = tcal_row + static_cast<usize>(p.tcal_mu_offsets[mu])
                                  + (static_cast<usize>(degree) - mu) * dimension;
                f64 acc_re = 0.0, acc_im = 0.0;
                for (usize source = mu; source <= p.base.lmax; ++source) {
                    const f64      t     = line[source - mu];
                    const unsigned phase = (static_cast<usize>(degree) + source) & 3U;
                    const usize    h_in  = source * (source + 1) / 2 + mu;
                    const f64      ur    = u_re[h_in];
                    const f64      ui    = u_im[h_in];
                    switch (phase) {
                        case 0: acc_re += t * ur; acc_im += t * ui; break;
                        case 1: acc_re -= t * ui; acc_im += t * ur; break;
                        case 2: acc_re -= t * ur; acc_im -= t * ui; break;
                        default: acc_re += t * ui; acc_im -= t * ur; break;
                    }
                }
                const f64 factor = mu == 0 ? 1.0 : 2.0;
                out_re[h] = factor * acc_re;
                out_im[h] = factor * acc_im;
            }
        }

        /** One block per (component, k node): real global-frame reconstruction. */
        __global__ void reconstruct_kernel(ReconstructParams p) {
            const usize k_local   = blockIdx.x;
            const usize local     = blockIdx.y;
            const usize component = p.component_begin + local;
            const usize k         = p.k_begin + k_local;
            f64* out = p.out + (local * p.k_count + k_local) * p.n_h;
            for (unsigned h = threadIdx.x; h < p.n_h; h += blockDim.x) {
                out[h] = 0.0;
            }
            __syncthreads();
            const f64   scale     = p.weights == nullptr ? 1.0 : p.weights[k];
            const usize n_values  = static_cast<usize>(p.tables.component_n_values[component]);
            const f64*  row       = p.tables.radial + p.tables.component_value_offsets[component] + k * n_values;
            const usize signature = static_cast<usize>(p.tables.component_signature[component]);
            const i32   frame     = p.tables.component_frame[component];
            const usize width     = 2 * p.m_max + 1;
            for (i32 channel = p.tables.signature_offsets[signature]; channel < p.tables.signature_offsets[signature + 1]; ++channel) {
                const i32 order   = p.tables.channel_order[channel];
                const i32 l_begin = p.tables.channel_l_begin[channel];
                const i32 l_end   = p.tables.channel_l_end[channel];
                const i32 step    = p.tables.channel_l_step[channel];
                const i32 v_off   = p.tables.channel_value_offset[channel];
                const usize n_degrees = static_cast<usize>((l_end - l_begin) / step + 1);
                for (usize j = 0; j < n_degrees; ++j) {
                    const i32   degree = l_begin + static_cast<i32>(j) * step;
                    const f64   value  = scale * row[v_off + j];
                    const usize base   = static_cast<usize>(degree) * static_cast<usize>(degree);
                    if (frame < 0) {
                        if (threadIdx.x == 0) {
                            out[base + static_cast<usize>(order + degree)] += value;
                        }
                    } else {
                        const f64* columns = p.frame_columns + static_cast<usize>(frame) * p.n_frame_values
                                             + static_cast<usize>(p.frame_offsets[degree]);
                        const usize column = static_cast<usize>(order + static_cast<i32>(p.m_max));
                        for (unsigned m_index = threadIdx.x; m_index < static_cast<unsigned>(2 * degree + 1); m_index += blockDim.x) {
                            out[base + m_index] += columns[m_index * width + column] * value;
                        }
                    }
                }
                __syncthreads();
            }
        }

        __global__ void operator_kernel(OperatorParams p) {
            const usize total = p.n_k * p.per_k;
            for (usize index = blockIdx.x * u64{blockDim.x} + threadIdx.x; index < total;
                 index += u64{gridDim.x} * blockDim.x) {
                const usize entry = index % p.per_k;
                const usize k     = index / p.per_k;
                const auto  mu        = static_cast<usize>(p.entry_mu[entry]);
                const auto  l_local   = static_cast<usize>(p.entry_l[entry]);
                const auto  lp_local  = static_cast<usize>(p.entry_lp[entry]);
                const usize dimension = p.lmax - mu + 1;
                const usize l_abs     = mu + l_local;
                const usize lp_abs    = mu + lp_local;
                const usize lower     = l_abs > lp_abs ? l_abs - lp_abs : lp_abs - l_abs;
                const usize upper     = l_abs + lp_abs;
                const f64* weights = p.moments + k * p.n_orders;
                const f64* block   = p.coefficients + static_cast<usize>(p.coeff_mu_offsets[mu]);
                f64 sum = 0.0;
                for (usize n = lower; n <= upper; n += 2) {
                    const f64 sign = (((upper - n) / 2) % 2 == 0) ? 1.0 : -1.0;
                    sum += block[(n * dimension + l_local) * dimension + lp_local] * sign * weights[n];
                }
                p.tcal[index] = 4.0 * 3.14159265358979323846 * sum;
            }
        }

        __global__ void transform_kernel(TransformParams p) {
            // One thread per (row g, other column b).
            const usize total = p.n_rows * p.n_other;
            for (usize index = blockIdx.x * u64{blockDim.x} + threadIdx.x; index < total;
                 index += u64{gridDim.x} * blockDim.x) {
                const usize g = index % p.n_rows;
                const usize b = index / p.n_rows;
                f64 sum = 0.0;
                for (i32 e = p.row_offsets[g]; e < p.row_offsets[g + 1]; ++e) {
                    const usize c = static_cast<usize>(p.columns[e]);
                    // left: in[c, b] (c canonical bra row); right: in[b, c] (b bra global row, c canonical ket col)
                    const f64 value = p.left ? p.in[c + b * p.in_ld] : p.in[b + c * p.in_ld];
                    sum += p.values[e] * value;
                }
                if (p.left) {
                    p.out[g + b * p.out_ld] = sum;
                } else {
                    p.out[b + g * p.out_ld] = sum;
                }
            }
        }

        /** The same closed form as fourier_sto::packed_pair_pair_index (contraction_plan.hpp). */
        __device__ inline u64 packed_pair_pair(u64 p, u64 q, u64 n_pairs) {
            if (p > q) {
                const u64 swap = p;
                p              = q;
                q              = swap;
            }
            return p * (2 * n_pairs - p + 1) / 2 + (q - p);
        }

        /** fourier_sto::pair_component_on_center (contraction_plan.hpp) on the device. */
        __device__ inline i32 pair_component_on_center(const ScatterParams& p, u64 pair, i32 center) {
            for (u64 slot = 0; slot < 2; ++slot) {
                const i32 component = p.pair_component_ids[2 * pair + slot];
                if (component >= 0 && p.component_center_rows[component] == center) {
                    return component;
                }
            }
            return -1;
        }

        __global__ void scatter_kernel(ScatterParams p) {
            const u64 total = static_cast<u64>(p.bra_count) * p.ket_count;
            for (u64 entry = blockIdx.x * u64{blockDim.x} + threadIdx.x; entry < total;
                 entry += u64{gridDim.x} * blockDim.x) {
                const u64 a = entry % p.bra_count;
                const u64 b = entry / p.bra_count;
                const u64 pair_p = static_cast<u64>(p.bra_owners[a]);
                const u64 pair_q = static_cast<u64>(p.ket_owners[b]);
                const u64 packed = packed_pair_pair(pair_p, pair_q, p.n_pairs);
                // Chunked output: only this pass's packed range is held. Every branch below
                // writes exactly output[packed], so filtering here keeps each kept entry's
                // accumulation identical to an unchunked run.
                if (packed < p.output_begin || packed >= p.output_end) {
                    continue;
                }
                f64* const out = p.output + (packed - p.output_begin);
                if (p.same_center) {
                    if (a <= b) { // upper triangle: owners increase within the centre, so a <= b <=> p <= q
                        *out += p.matrix[entry];
                    }
                    continue;
                }
                if (pair_p == pair_q) {
                    *out += 2.0 * p.matrix[entry];
                    continue;
                }
                const i32 q_on_bra = pair_component_on_center(p, pair_q, p.bra_center);
                const i32 p_on_ket = pair_component_on_center(p, pair_p, p.ket_center);
                if (q_on_bra < 0 || p_on_ket < 0) {
                    *out += p.matrix[entry];
                    continue;
                }
                const u64 partner = (static_cast<u64>(q_on_bra) - p.bra_begin)
                                    + (static_cast<u64>(p_on_ket) - p.ket_begin) * p.bra_count;
                if (entry < partner) {
                    *out += p.matrix[entry] + p.matrix[partner];
                }
            }
        }

        void require_block(int block_threads) {
            if (block_threads < 32 || block_threads % 32 != 0 || block_threads > 1024) {
                throw std::invalid_argument("kernel block size must be a warp multiple");
            }
        }

        [[nodiscard]] unsigned grid_1d(usize total, int block_threads) {
            const usize blocks = (total + static_cast<usize>(block_threads) - 1) / static_cast<usize>(block_threads);
            return static_cast<unsigned>(blocks < usize{65535} * 32 ? blocks : usize{65535} * 32);
        }

    } // namespace

    void launch_composite(const CompositeParams& params, cudaStream_t stream) {
        const usize total = params.n_slots * (params.lmax + 1) * (params.lmax + 1) * (2 * params.m_max + 1);
        if (total == 0) {
            return;
        }
        composite_kernel<<<grid_1d(total, 128), 128, 0, stream>>>(params);
        CUDAX_CHECK(cudaGetLastError());
    }

    bool configure_shared_memory(usize bytes) {
        const int limit = static_cast<int>(bytes);
        if (cudaFuncSetAttribute(rotate_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, limit) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (cudaFuncSetAttribute(couple_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, limit) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return true;
    }

    void launch_rotate(const RotateParams& params, int block_threads, cudaStream_t stream) {
        require_block(block_threads);
        if (params.component_count == 0 || params.k_count == 0) {
            return;
        }
        const usize tiles = (params.k_count + static_cast<usize>(params.k_tile) - 1) / static_cast<usize>(params.k_tile);
        const dim3  grid(static_cast<unsigned>(tiles), static_cast<unsigned>(params.component_count));
        const usize shared_bytes = ((params.composite_in_shared ? 2 * params.composite_values : 0) + 2 * params.n_h) * sizeof(f64);
        rotate_kernel<<<grid, block_threads, shared_bytes, stream>>>(params);
        CUDAX_CHECK(cudaGetLastError());
    }

    void launch_couple(const CoupleParams& params, int block_threads, cudaStream_t stream) {
        require_block(block_threads);
        if (params.base.component_count == 0 || params.base.k_count == 0) {
            return;
        }
        const dim3  grid(static_cast<unsigned>(params.base.k_count), static_cast<unsigned>(params.base.component_count));
        const usize shared_bytes = ((params.base.composite_in_shared ? 2 * params.base.composite_values : 0) + 2 * params.base.n_h) * sizeof(f64);
        couple_kernel<<<grid, block_threads, shared_bytes, stream>>>(params);
        CUDAX_CHECK(cudaGetLastError());
    }

    void launch_reconstruct(const ReconstructParams& params, int block_threads, cudaStream_t stream) {
        require_block(block_threads);
        if (params.component_count == 0 || params.k_count == 0) {
            return;
        }
        const dim3 grid(static_cast<unsigned>(params.k_count), static_cast<unsigned>(params.component_count));
        reconstruct_kernel<<<grid, block_threads, 0, stream>>>(params);
        CUDAX_CHECK(cudaGetLastError());
    }

    void launch_operator(const OperatorParams& params, cudaStream_t stream) {
        const usize total = params.n_k * params.per_k;
        operator_kernel<<<grid_1d(total, 256), 256, 0, stream>>>(params);
        CUDAX_CHECK(cudaGetLastError());
    }

    void launch_transform(const TransformParams& params, cudaStream_t stream) {
        const usize total = params.n_rows * params.n_other;
        if (total == 0) {
            return;
        }
        transform_kernel<<<grid_1d(total, 256), 256, 0, stream>>>(params);
        CUDAX_CHECK(cudaGetLastError());
    }

    void launch_scatter(const ScatterParams& params, cudaStream_t stream) {
        const usize total = params.bra_count * params.ket_count;
        if (total == 0) {
            return;
        }
        scatter_kernel<<<grid_1d(total, 256), 256, 0, stream>>>(params);
        CUDAX_CHECK(cudaGetLastError());
    }

} // namespace fourier_sto::cuda

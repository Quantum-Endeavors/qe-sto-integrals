/*
 * J and K from packed integrals on the GPU.
 *
 * Row p = (mu nu) of the lower triangle of the pair matrix is a sequence of runs of constant lambda,
 * each contiguous in memory: sigma = 0..lambda for lambda < mu, sigma = 0..nu for lambda = mu. One
 * block takes one row, one warp one run. Every exchange contribution of a row lands in rows mu and nu
 * of K, which the block accumulates in shared memory and adds to the global matrix once.
 */

#include "cudax/check.cuh"
#include "cudax/device_buf.cuh"
#include "cudax/pinned_buf.cuh"
#include "cudax/stage_clock.cuh"
#include "cudax/stream.cuh"
#include "sto_dft/packed_eri.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>

namespace sto_dft {

    namespace {

        constexpr int kThreads = 256; // per block of the exchange kernel

        __device__ inline u64 row_start(u64 p) { return p * (p + 1) / 2; }

        /** Adds up one value per thread; the total arrives in thread 0. `shared`: blockDim / 32 values. */
        __device__ inline f64 block_sum(f64 value, f64* shared) {
            for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_down_sync(0xffffffffU, value, offset);
            const int warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
            if ((threadIdx.x & 31) == 0) shared[warp] = value;
            __syncthreads();
            f64 total = 0.0;
            if (threadIdx.x == 0)
                for (int w = 0; w < warps; ++w) total += shared[w];
            return total;
        }

        __device__ inline f64 warp_sum(f64 value) {
            for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_down_sync(0xffffffffU, value, offset);
            return value;
        }

        /** D over pairs, off-diagonal ones doubled: turns J into a symmetric matrix-vector product. */
        __global__ void k_pair_density(const f64* __restrict__ density, f64* __restrict__ pairs, int n) {
            const u64 t = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (t >= static_cast<u64>(n) * n) return;
            const u64 i = t / n, j = t % n;
            if (j <= i) pairs[row_start(i) + j] = density[t] * (i == j ? 1.0 : 2.0);
        }

        /** Pair vector -> J, half exchange -> K = A + A^T. Either input may be null. */
        __global__ void k_finish(const f64* __restrict__ pairs, const f64* __restrict__ half, f64* __restrict__ coulomb,
                                 f64* __restrict__ exchange, int n) {
            const u64 t = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (t >= static_cast<u64>(n) * n) return;
            const u64 i = t / n, j = t % n;
            if (pairs != nullptr) coulomb[t] = pairs[i >= j ? row_start(i) + j : row_start(j) + i];
            if (half != nullptr) exchange[t] = half[t] + half[j * n + i];
        }

        /**
         * J alone: y = A x with A the packed symmetric pair matrix. Each block owns Rows x Columns of it,
         * keeps the partial sums in registers and issues one atomic per row and column.
         */
        template<int Rows, int Columns, int Threads>
        __global__ void k_coulomb(const f64* __restrict__ values, u64 first, const f64* __restrict__ x, f64* __restrict__ y,
                                  u64 row_begin, u64 row_end) {
            constexpr int kPerThread = Columns / Threads;
            const u64 r0 = row_begin + static_cast<u64>(blockIdx.y) * Rows;
            const u64 c0 = static_cast<u64>(blockIdx.x) * Columns;
            const u64 r1 = r0 + Rows < row_end ? r0 + Rows : row_end;
            if (r0 >= row_end || c0 >= r1) return; // nothing at or below the diagonal here
            f64 row_sum[Rows], column_sum[kPerThread];
            for (int i = 0; i < Rows; ++i) row_sum[i] = 0.0;
            for (int i = 0; i < kPerThread; ++i) column_sum[i] = 0.0;
            for (u64 p = r0; p < r1; ++p) {
                const f64  xp  = x[p];
                const f64* row = values + (row_start(p) - first);
                for (int c = 0; c < kPerThread; ++c) {
                    const u64 q = c0 + threadIdx.x + static_cast<u64>(c) * Threads;
                    if (q > p) break;
                    const f64 v = row[q];
                    row_sum[p - r0] += v * x[q];
                    if (q != p) column_sum[c] += v * xp;
                }
            }
            __shared__ f64 scratch[Threads / 32];
            for (u64 p = r0; p < r1; ++p) {
                const f64 total = block_sum(row_sum[p - r0], scratch);
                if (threadIdx.x == 0) atomicAdd(&y[p], total);
                __syncthreads();
            }
            for (int c = 0; c < kPerThread; ++c) {
                const u64 q = c0 + threadIdx.x + static_cast<u64>(c) * Threads;
                if (q < r1 && column_sum[c] != 0.0) atomicAdd(&y[q], column_sum[c]);
            }
        }

        /** Doubles of shared memory k_exchange needs. */
        constexpr usize exchange_shared(usize n, usize warps, bool own_rows) {
            return own_rows ? (2 + 2 * warps) * (n + 1) + warps : 4 * n + warps;
        }

        /**
         * K, and J with it when WithCoulomb. No NVIDIA GPU has a native double-precision atomic in shared
         * memory (it compiles to a compare-and-swap loop), so OwnRows gives every warp its own copy of the
         * two K rows; for large N, where those copies do not fit, the warps share one copy atomically.
         */
        template<bool WithCoulomb, bool OwnRows>
        __global__ void __launch_bounds__(kThreads, 4)
            k_exchange(const f64* __restrict__ values, u64 first, const f64* __restrict__ density, const f64* __restrict__ x,
                       f64* __restrict__ y, f64* __restrict__ half, int n, u64 row_begin) {
            extern __shared__ f64 shared[];
            const int warps  = blockDim.x >> 5;
            const int copies = OwnRows ? warps : 1;
            // n + 1: rows of different warps then start on different banks
            const int stride = OwnRows ? n + 1 : n;
            f64 *d_mu = shared, *d_nu = shared + stride, *k_mu = shared + 2 * stride;
            f64 *k_nu = k_mu + copies * stride, *scratch = k_nu + copies * stride;

            const u64 p  = row_begin + blockIdx.x;
            int       mu = static_cast<int>((sqrt(8.0 * static_cast<f64>(p) + 1.0) - 1.0) * 0.5);
            while (row_start(mu) > p) --mu;
            while (row_start(mu + 1) <= p) ++mu;
            const int  nu      = static_cast<int>(p - row_start(mu));
            const bool one_row = mu == nu;

            for (int i = threadIdx.x; i < n; i += blockDim.x) {
                d_mu[i] = density[static_cast<usize>(mu) * n + i];
                d_nu[i] = density[static_cast<usize>(nu) * n + i];
            }
            for (int i = threadIdx.x; i < 2 * copies * stride; i += blockDim.x) k_mu[i] = 0.0;
            __syncthreads();

            const f64* row  = values + (row_start(p) - first);
            const int  warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
            f64*       my_mu = OwnRows ? k_mu + warp * stride : k_mu;
            f64*       my_nu = OwnRows ? k_nu + warp * stride : k_nu;
            const f64  xp    = WithCoulomb ? x[p] : 0.0;
            f64        j_row = 0.0;

            for (int lam = mu - warp; lam >= 0; lam -= warps) { // longest runs first
                const u64 q0   = row_start(lam);
                const int last = lam == mu ? nu : lam;
                const f64 d_nu_lam = d_nu[lam], d_mu_lam = d_mu[lam];
                f64       sum_mu = 0.0, sum_nu = 0.0;
                for (int sig = lane; sig <= last; sig += 32) {
                    const f64  v        = row[q0 + sig];
                    const bool diagonal = lam == mu && sig == nu; // (mu nu|mu nu): counted once
                    const f64  w        = diagonal ? 0.5 * v : v;
                    sum_mu += w * d_nu[sig];
                    if (!one_row) sum_nu += w * d_mu[sig];
                    if (sig != lam) {
                        if constexpr (OwnRows) {
                            my_mu[sig] += w * d_nu_lam;
                            if (!one_row) my_nu[sig] += w * d_mu_lam;
                        } else {
                            atomicAdd(&my_mu[sig], w * d_nu_lam);
                            if (!one_row) atomicAdd(&my_nu[sig], w * d_mu_lam);
                        }
                    }
                    if constexpr (WithCoulomb) {
                        j_row += v * x[q0 + sig];
                        if (!diagonal) atomicAdd(&y[q0 + sig], v * xp);
                    }
                }
                // lanes hold distinct sigma only within one run: bring the warp back together before the next
                __syncwarp();
                sum_mu = warp_sum(sum_mu);
                if (!one_row) sum_nu = warp_sum(sum_nu);
                if (lane == 0) {
                    if constexpr (OwnRows) {
                        my_mu[lam] += sum_mu;
                        if (!one_row) my_nu[lam] += sum_nu;
                    } else {
                        atomicAdd(&my_mu[lam], sum_mu);
                        if (!one_row) atomicAdd(&my_nu[lam], sum_nu);
                    }
                }
                __syncwarp();
            }

            if constexpr (WithCoulomb) {
                const f64 total = block_sum(j_row, scratch);
                if (threadIdx.x == 0) atomicAdd(&y[p], total);
            }
            __syncthreads();
            for (int i = threadIdx.x; i < n; i += blockDim.x) {
                f64 a = 0.0, b = 0.0;
                for (int c = 0; c < copies; ++c) {
                    a += k_mu[c * stride + i];
                    b += k_nu[c * stride + i];
                }
                if (a != 0.0) atomicAdd(&half[static_cast<usize>(mu) * n + i], a);
                if (b != 0.0) atomicAdd(&half[static_cast<usize>(nu) * n + i], b);
            }
        }

        unsigned blocks(u64 work, u64 per_block) { return static_cast<unsigned>((work + per_block - 1) / per_block); }

        /** Consecutive rows of the pair matrix. */
        struct Rows {
            u64 begin, end;

            [[nodiscard]] u64 first() const { return pair_index(begin, 0); }
            [[nodiscard]] u64 count() const { return pair_index(end, 0) - first(); }
        };

        /** The most rows from `begin` on that fit into `capacity` values. */
        Rows take_rows(u64 begin, u64 pairs, u64 capacity) {
            u64 lo = begin, hi = pairs;
            while (lo < hi) {
                const u64 mid = (lo + hi + 1) / 2;
                if (Rows{begin, mid}.count() <= capacity)
                    lo = mid;
                else
                    hi = mid - 1;
            }
            return {begin, lo};
        }

        class CudaCoulombExchange final : public CoulombExchange {
          public:
            CudaCoulombExchange(const EriSource& source, usize device_bytes) :
                n_(static_cast<int>(source.functions)), pairs_(source.pairs()), density_(nn()), result_(nn()), half_(nn()),
                pair_density_(pairs_), pair_coulomb_(pairs_) {
                choose_exchange_kernel();
                const u64 capacity = device_bytes / sizeof(f64);
                Rows      resident{0, pairs_};
                if (source.size() > capacity) {
                    // the integrals do not fit: keep room for the streaming buffers, then as many as possible
                    const u64 buffer = std::max(pairs_, std::min(kChunk, capacity / (2 * kBuffers)));
                    if (capacity < kBuffers * buffer)
                        throw std::runtime_error("the two-electron integrals do not fit: no device memory left to stream them");
                    resident = take_rows(0, pairs_, capacity - kBuffers * buffer);
                    for (auto& b : buffers_) b = cudax::DeviceBuf<f64>(buffer);
                    for (u64 row = resident.end; row < pairs_; row = chunks_.back().end)
                        chunks_.push_back(take_rows(row, pairs_, buffer));
                }
                resident_rows_ = resident.end;
                values_        = cudax::DeviceBuf<f64>(resident.count());
                upload(source, resident.count());
                streamed_ = cudax::PinnedBuf<f64>(source.size() - resident.count());
                for (u64 done = 0; done < streamed_.size(); done += kChunk)
                    source.read(resident.count() + done,
                                streamed_.span().subspan(done, std::min<u64>(kChunk, streamed_.size() - done)));
            }

            void build(std::span<const f64> density, std::span<f64> coulomb, std::span<f64> exchange) override {
                const cudaStream_t main = stream_.get();
                const bool         j = !coulomb.empty(), k = !exchange.empty();
                cudax::StageClock  clock{j && k ? "J and K" : j ? "J" : "K"};
                density_.copy_from_host(density);
                if (j) {
                    CUDAX_CHECK(cudaMemsetAsync(pair_coulomb_.data(), 0, pair_coulomb_.size_bytes(), main));
                    k_pair_density<<<blocks(nn(), 256), 256, 0, main>>>(density_.data(), pair_density_.data(), n_);
                    CUDAX_CHECK(cudaGetLastError());
                }
                if (k) CUDAX_CHECK(cudaMemsetAsync(half_.data(), 0, half_.size_bytes(), main));
                if (!chunks_.empty()) CUDAX_CHECK(cudaStreamSynchronize(main)); // the other streams read these

                if (resident_rows_ > 0) launch({0, resident_rows_}, values_.data(), j, k, main);
                // Copy and kernel of one buffer share a stream, so a buffer is not overwritten while in use,
                // and the copies of one buffer overlap the kernels of the others.
                for (usize c = 0; c < chunks_.size(); ++c) {
                    const Rows&        rows   = chunks_[c];
                    const usize        b      = c % kBuffers;
                    const cudaStream_t stream = streams_[b].get();
                    CUDAX_CHECK(cudaMemcpyAsync(buffers_[b].data(),
                                                streamed_.data() + (rows.first() - pair_index(resident_rows_, 0)),
                                                rows.count() * sizeof(f64), cudaMemcpyHostToDevice, stream));
                    launch(rows, buffers_[b].data(), j, k, stream);
                }
                for (auto& s : streams_) CUDAX_CHECK(cudaStreamSynchronize(s.get()));

                k_finish<<<blocks(nn(), 256), 256, 0, main>>>(j ? pair_coulomb_.data() : nullptr, k ? half_.data() : nullptr,
                                                              density_.data(), result_.data(), n_);
                CUDAX_CHECK(cudaGetLastError());
                CUDAX_CHECK(cudaStreamSynchronize(main));
                if (j) density_.copy_to_host(coulomb); // k_finish left J where the density was
                if (k) result_.copy_to_host(exchange);
                clock.lap("total");
            }

            [[nodiscard]] usize functions() const noexcept override { return static_cast<usize>(n_); }
            [[nodiscard]] u64   resident() const noexcept override { return values_.size(); }
            [[nodiscard]] usize device_bytes() const noexcept override {
                usize sum = 0;
                for (const auto* b : {&density_, &result_, &half_, &pair_density_, &pair_coulomb_, &values_, &buffers_[0],
                                      &buffers_[1], &buffers_[2]})
                    sum += b->size_bytes();
                return sum;
            }

          private:
            static constexpr u64   kChunk   = u64{1} << 24; // values per copied piece at most (128 MiB)
            static constexpr usize kBuffers = 3;

            [[nodiscard]] usize nn() const { return static_cast<usize>(n_) * static_cast<usize>(n_); }

            /** The first `count` integrals into values_; one piece is read while the one before is copied. */
            void upload(const EriSource& source, u64 count) {
                constexpr u64         kPiece = u64{1} << 22; // values
                cudax::PinnedBuf<f64> stage[2];
                cudax::Event          copied[2];
                for (auto& s : stage) s = cudax::PinnedBuf<f64>(std::min(count, kPiece));
                try {
                    for (u64 done = 0, piece = 0; done < count; done += kPiece, ++piece) {
                        const u64   size = std::min(kPiece, count - done);
                        const usize b    = piece % 2;
                        CUDAX_CHECK(cudaEventSynchronize(copied[b].get()));
                        source.read(done, stage[b].span().first(size));
                        CUDAX_CHECK(cudaMemcpyAsync(values_.data() + done, stage[b].data(), size * sizeof(f64),
                                                    cudaMemcpyHostToDevice, stream_.get()));
                        CUDAX_CHECK(cudaEventRecord(copied[b].get(), stream_.get()));
                    }
                } catch (...) {
                    (void)cudaStreamSynchronize(stream_.get()); // the buffers are freed on the way out
                    throw;
                }
                CUDAX_CHECK(cudaStreamSynchronize(stream_.get()));
            }

            void choose_exchange_kernel() {
                int per_block = 0, per_sm = 0;
                CUDAX_CHECK(cudaDeviceGetAttribute(&per_block, cudaDevAttrMaxSharedMemoryPerBlock, 0));
                CUDAX_CHECK(cudaDeviceGetAttribute(&per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, 0));
                const usize n = static_cast<usize>(n_);
                for (const usize warps : {8, 4}) {
                    const usize bytes = exchange_shared(n, warps, true) * sizeof(f64);
                    // worth it only while enough warps fit on a multiprocessor to keep it busy
                    if (bytes > static_cast<usize>(per_block) || static_cast<usize>(per_sm) / bytes * warps < 32) continue;
                    own_rows_     = true;
                    threads_      = static_cast<int>(32 * warps);
                    shared_bytes_ = bytes;
                    return;
                }
                threads_      = kThreads;
                shared_bytes_ = exchange_shared(n, kThreads / 32, false) * sizeof(f64);
                if (shared_bytes_ > static_cast<usize>(per_block))
                    throw std::runtime_error("the basis is too large for exact exchange on this GPU");
            }

            void launch(const Rows& rows, const f64* values, bool j, bool k, cudaStream_t stream) {
                if (!k) {
                    constexpr int kRows = 16, kColumns = 512, kCoulombThreads = 128;
                    const dim3    grid(blocks(rows.end, kColumns), blocks(rows.end - rows.begin, kRows));
                    k_coulomb<kRows, kColumns, kCoulombThreads><<<grid, kCoulombThreads, 0, stream>>>(
                        values, rows.first(), pair_density_.data(), pair_coulomb_.data(), rows.begin, rows.end);
                } else if (j) {
                    own_rows_ ? exchange<true, true>(rows, values, stream) : exchange<true, false>(rows, values, stream);
                } else {
                    own_rows_ ? exchange<false, true>(rows, values, stream) : exchange<false, false>(rows, values, stream);
                }
                CUDAX_CHECK(cudaGetLastError());
            }

            template<bool WithCoulomb, bool OwnRows>
            void exchange(const Rows& rows, const f64* values, cudaStream_t stream) {
                k_exchange<WithCoulomb, OwnRows><<<static_cast<unsigned>(rows.end - rows.begin), threads_, shared_bytes_, stream>>>(
                    values, rows.first(), density_.data(), pair_density_.data(), pair_coulomb_.data(), half_.data(), n_,
                    rows.begin);
            }

            int                    n_;
            u64                    pairs_;
            cudax::DeviceBuf<f64>  density_, result_, half_, pair_density_, pair_coulomb_;
            cudax::DeviceBuf<f64>  values_; // rows 0 .. resident_rows_
            u64                    resident_rows_ = 0;
            cudax::PinnedBuf<f64>  streamed_; // the rest
            vec<Rows>              chunks_;
            cudax::DeviceBuf<f64>  buffers_[kBuffers];
            cudax::Stream          stream_, streams_[kBuffers];
            bool                   own_rows_     = false;
            int                    threads_      = kThreads;
            usize                  shared_bytes_ = 0;
        };

    } // namespace

    std::unique_ptr<CoulombExchange> make_cuda_coulomb_exchange(const EriSource& source, usize device_bytes) {
        return std::make_unique<CudaCoulombExchange>(source, device_bytes);
    }

} // namespace sto_dft

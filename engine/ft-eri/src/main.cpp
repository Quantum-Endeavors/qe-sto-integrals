/*
 * ft_eri — fused canonical pair-cache generation and ERI contraction.
 *
 *   ft_eri <plan.json> [-c coefficients.h5] [-o eri.h5] [--values-into result.h5:eri] [--streams S] [--max-columns N]
 *          [--threads T] [--k-chunk N] [--no-profile] [--progress] [--no-pipeline]
 *          [--contraction-tolerance E] [--profile-generation] [--host-moments] [--device-memory-mb M] [--output-chunk-mb M] [--output-host | --output-device]
 *          [--one-centre exact|off] [--two-centre exact|off]
 *          [--tail-nodes M] [--tail-beta-cap B] [--tail-scale2 A2] [--tail-seed N]
 *          [--tail-phase P] [--tail-numeric-same-center] [--tail-moment-phase P]
 *          [--tail-k-break-factor F] [--tail-model TABLES.bin [--tail-degree D] [--shift-on true|false]] [--tail TAIL.f64]
 *
 * --tail-nodes M > 0 adds the infinite momentum tail [K, inf) with the
 * M-node shared-pole rational Filon rule (ft_eri/tail_rule.hpp): the cache's
 * momentum axis is extended by M nodes, same-centre tail samples come from the
 * exact STO transforms, two-centre ones from the generator on refined radial
 * grids, and the contraction runs unchanged over the extended axis. Without
 * it the program is the finite-band program it always was (bitwise).
 *
 * --tail-model TABLES.bin adds the Taylor-model momentum tail instead (../taylor-tail,
 * ft_tail::TailModel: symmetric two-centre Taylor models of degree D, default 4): computed on
 * its own stream beside the contraction and added to each output chunk before it is written.
 * One- and two-centre entries are then overwritten by the exact closed forms as usual. The
 * "TAIL ..." stdout line reports it. --tail-nodes and --tail-model are exclusive. Past
 * 2 zeta_max / K = 0.8 the model tail shifts its series centre for the tight components (converges up
 * to zeta_max = 0.62 K); --shift-on false turns that off (the earlier behaviour: refused past 0.8).
 *
 * --tail TAIL.f64 adds a precomputed momentum tail to every entry as it is written: raw
 * little-endian float64 in this file's packed order (certified-sto-tail), read sequentially,
 * so a FIFO works (the certified tail streaming in beside the contraction). One- and
 * two-centre entries are then overwritten by the exact closed forms as usual. Exclusive with
 * --tail-nodes and --tail-model.
 *
 * A plan with the option omega > 0 asks for the long-range operator erf(omega r)/r instead of 1/r:
 * the same program with exp(-k^2/(4 omega^2)) in the momentum weights, the same-centre pair
 * densities from their exact transforms, and no tail and no exact pass (both are for 1/r).
 *
 * --contraction-tolerance E (default 0) lets the contraction leave out angular degrees that change
 * an entry by at most E (../eri/include/fourier_sto/degree_truncation.hpp); 0 keeps every degree.
 *
 * --values-into FILE:DATASET writes the ERIs, in the order of docs/result-format.md, as a new dataset
 * of that HDF5 file (created if needed) instead of into the output file, which keeps everything else.
 *
 * Reads the plan, builds the cache layouts on the host, generates the
 * canonical channel payload on the device, runs ../eri's CUDA contraction on
 * the resident payload (directed rotation records generated per task), and
 * writes the packed ERIs (format "fourier_sto_packed_eris" v1). Nothing but the ERI file touches the disk. With the
 * default --one-centre exact, every one-centre entry is overwritten by the
 * exact closed form as the tensor is written (../eri/include/fourier_sto/
 * one_centre_eri.hpp); the "ONE_CENTRE ..." stdout line reports count and time.
 * --two-centre exact (default) does the same for every two-centre entry
 * (fourier_sto/two_centre_eri.hpp), evaluated on host threads while the GPU
 * works; the "TWO_CENTRE ..." line reports it. --three-centre exact (default)
 * overwrites every (AA|BC) entry with the exact-potential grid value
 * (fourier_sto/three_centre_eri.hpp), also on host threads; "THREE_CENTRE ...".
 *
 * The Legendre coupling coefficients (universal, one small HDF5 file per
 * lmax) come from -c or the FT_ERI_COEFFICIENTS environment variable.
 */

#include "cudax/runtime.hpp"
#include "ft_eri/cache_assembly.hpp"
#include "ft_eri/generator.hpp"
#include "ft_eri/moments.hpp"
#include "ft_eri/plan.hpp"
#include "ft_eri/rotation_source.hpp"
#include "ft_eri/tail_rule.hpp"
#include "ft_eri/tail_samples.hpp"
#include "fourier_sto/contraction_plan.hpp"
#include "fourier_sto/cuda/three_centre.hpp"
#include "fourier_sto/cuda_contraction.hpp"
#include "fourier_sto/eri_output.hpp"
#include "fourier_sto/legendre_coefficients.hpp"
#include "fourier_sto/slot_ordered_values.hpp"
#include "tail_model.hpp"
#include "fourier_sto/threads.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <exception>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <utility>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

    using Clock = std::chrono::steady_clock;

    [[nodiscard]] double since_ms(Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }

    struct Arguments {
        std::filesystem::path plan;
        std::filesystem::path coefficients;
        std::filesystem::path output = "eri_packed.h5";
        std::filesystem::path values_file; // --values-into FILE:DATASET: the values go there, in slot order
        std::string           values_dataset;
        size_t                streams        = 3;
        size_t                max_columns    = 512;
        size_t                threads        = 0;
        usize                 k_chunk        = 0;
        bool                  profile        = true;
        bool                  progress       = false;
        bool                  pipeline       = true;
        double                contraction_tolerance = fourier_sto::CudaContractionOptions{}.tolerance;
        bool                  profile_generation = false;
        bool                  host_moments       = false; // the host moment table instead of the device one
        usize                 device_memory_mb   = 0;     // the contraction uses at most this much; 0 = what is free
        usize                 output_chunk_mb    = 0;     // 0 = whole tensor on the device when it fits
        fourier_sto::CudaContractionOptions::OutputPlacement output_placement =
            fourier_sto::CudaContractionOptions::OutputPlacement::Auto;
        // The exact 1/r passes; unset = exact, or off for the long-range operator (they are 1/r only).
        std::optional<fourier_sto::OneCentreMode>   one_centre;   // closed-form one-centre ERIs
        std::optional<fourier_sto::TwoCentreMode>   two_centre;   // prolate two-centre ERIs
        std::optional<fourier_sto::ThreeCentreMode> three_centre; // (AA|BC) on a Becke grid
        // Infinite tail (0 nodes = off).
        size_t tail_nodes              = 0;
        double tail_beta_cap           = 70.0;
        double tail_scale2             = 0.0;  // 0 = K (sqrt(K^2 + beta_cap^2) - K)
        size_t tail_seed               = 400;
        double tail_phase              = 12.566370614359172; // Bessel phase per radial panel of the tail grids
        int    tail_transform          = 1;
        bool   tail_numeric_same_center = false;
        double tail_moment_phase       = 6.283185307179586;
        double tail_k_break_factor     = 1.0;
        // Precomputed tail file / FIFO (empty = off): raw float64, packed order (certified-sto-tail).
        std::filesystem::path tail;
        // Taylor-model tail (empty = off).
        std::filesystem::path tail_model;  // tables file (../taylor-tail/data/tail_tables_v1.bin)
        bool                  tail_shift_on = true;  // --shift-on false: the tail's series is never shifted (earlier behaviour)
        int                   tail_degree = 6;  // degree 6: same values as the earlier tail; 4 is faster but adds up to 2.4e-13 on tight cores
    };

    /** Reader of a packed float64 tail, added to the ERIs chunk by chunk, in order, on host
     *  threads. Regular file: parallel pread at write time. FIFO (the tail process running side
     *  by side): a background thread prefetches the stream into host memory from the start, so
     *  the transfer overlaps the contraction (up to FT_ERI_TAIL_PREFETCH_GB, default 64; any
     *  rest is read at write time). */
    class TailStream {
      public:
        TailStream(const std::filesystem::path& path, usize expected)
            : fd_(::open(path.c_str(), O_RDONLY)), expected_(expected) {
            if (fd_ < 0) {
                throw std::runtime_error("cannot open the tail file " + path.string());
            }
            struct stat st {};
            ::fstat(fd_, &st);
            fifo_ = S_ISFIFO(st.st_mode);
            threads_ = std::clamp<unsigned>(std::thread::hardware_concurrency(), 1u, 16u);
            if (fifo_) {
#ifdef F_SETPIPE_SZ
                (void)::fcntl(fd_, F_SETPIPE_SZ, 1 << 20); // larger pipe: fewer wake-ups (best effort)
#endif
                double gb = 64.0;
                if (const char* env = std::getenv("FT_ERI_TAIL_PREFETCH_GB")) {
                    gb = std::stod(env);
                }
                prefetch_n_ = std::min<usize>(expected_, static_cast<usize>(gb * (1u << 30) / sizeof(f64)));
                buffer_.reset(new f64[std::max<usize>(prefetch_n_, 1)]); // uninitialised on purpose
                prefetcher_ = std::thread([this] { prefetch(); });
            }
        }
        ~TailStream() {
            if (prefetcher_.joinable()) {
                prefetcher_.join();
            }
            ::close(fd_);
        }
        TailStream(const TailStream&)            = delete;
        TailStream& operator=(const TailStream&) = delete;

        /** values + tail[offset, offset + n) into out; offsets must arrive in order. */
        void add(usize offset, std::span<const f64> values, std::vector<f64>& out) {
            const auto start = Clock::now();
            if (offset != consumed_) {
                throw std::runtime_error("tail: chunk at " + std::to_string(offset) + " but " +
                                         std::to_string(consumed_) + " values consumed (out of order)");
            }
            const usize n = values.size();
            out.resize(n);
            // [offset, split) comes from the prefetch buffer, [split, offset + n) straight from the fd
            usize split = offset;
            if (fifo_) {
                split = std::clamp(prefetch_n_, offset, offset + n);
                if (split > offset) {
                    std::unique_lock lock(mutex_);
                    ready_.wait(lock, [&] { return available_ >= split || failed_; });
                    if (available_ < split) {
                        throw std::runtime_error("tail: stream ended early (the tail process failed?)");
                    }
                }
                if (split < offset + n) {
                    if (prefetcher_.joinable()) {
                        prefetcher_.join();
                    }
                    read_all(reinterpret_cast<char*>(out.data() + (split - offset)), (offset + n - split) * sizeof(f64));
                }
            }
            const unsigned t = n < (usize{1} << 20) ? 1u : threads_;
            std::vector<f64>  maxima(t, 0.0);
            std::vector<char> failed(t, 0);
            auto work = [&](unsigned k) {
                const usize lo = n * k / t, hi = n * (k + 1) / t;
                if (!fifo_ && !pread_all(reinterpret_cast<char*>(out.data() + lo), (hi - lo) * sizeof(f64),
                                         static_cast<off_t>((offset + lo) * sizeof(f64)))) {
                    failed[k] = 1;
                    return;
                }
                f64 m = 0.0;
                for (usize i = lo; i < hi; ++i) {
                    const usize g = offset + i;
                    const f64   v = g < split ? buffer_[g] : out[i];
                    m      = std::max(m, std::abs(v));
                    out[i] = values[i] + v;
                }
                maxima[k] = m;
            };
            if (t == 1) {
                work(0);
            } else {
                std::vector<std::thread> pool;
                for (unsigned k = 0; k < t; ++k) {
                    pool.emplace_back(work, k);
                }
                for (auto& w : pool) {
                    w.join();
                }
            }
            if (std::find(failed.begin(), failed.end(), 1) != failed.end()) {
                throw std::runtime_error("tail: file ended before value " + std::to_string(offset + n));
            }
            max_abs_ = std::max(max_abs_, *std::max_element(maxima.begin(), maxima.end()));
            consumed_ += n;
            ms_ += since_ms(start);
        }
        void finish() {
            if (prefetcher_.joinable()) {
                prefetcher_.join();
            }
            char extra = 0;
            const bool more = fifo_ ? ::read(fd_, &extra, 1) > 0
                                    : ::pread(fd_, &extra, 1, static_cast<off_t>(expected_ * sizeof(f64))) > 0;
            if (consumed_ != expected_ || more) {
                throw std::runtime_error("tail: size does not match the " + std::to_string(expected_) + " ERIs");
            }
        }
        [[nodiscard]] std::string report() const {
            char line[224];
            std::snprintf(line, sizeof line,
                          "TAIL mode=add source=%s count=%zu prefetched=%zu read_add_ms=%.3f max_abs_tail=%.3e",
                          fifo_ ? "fifo" : "file", static_cast<size_t>(consumed_), static_cast<size_t>(prefetch_n_),
                          ms_, max_abs_);
            return line;
        }

      private:
        void prefetch() {
            char*       dst   = reinterpret_cast<char*>(buffer_.get());
            const usize total = prefetch_n_ * sizeof(f64);
            usize       done  = 0;
            while (done < total) {
                const ssize_t got = ::read(fd_, dst + done, std::min<usize>(total - done, usize{1} << 26));
                if (got <= 0) {
                    std::lock_guard lock(mutex_);
                    failed_ = true;
                    ready_.notify_all();
                    return;
                }
                done += static_cast<usize>(got);
                std::lock_guard lock(mutex_);
                available_ = done / sizeof(f64);
                ready_.notify_all();
            }
        }
        void read_all(char* dst, usize bytes) {
            while (bytes > 0) {
                const ssize_t got = ::read(fd_, dst, std::min<usize>(bytes, usize{1} << 30));
                if (got <= 0) {
                    throw std::runtime_error("tail: stream ended early (the tail process failed?)");
                }
                dst += got;
                bytes -= static_cast<usize>(got);
            }
        }
        bool pread_all(char* dst, usize bytes, off_t at) const {
            while (bytes > 0) {
                const ssize_t got = ::pread(fd_, dst, std::min<usize>(bytes, usize{1} << 30), at);
                if (got <= 0) {
                    return false;
                }
                dst += got;
                at += got;
                bytes -= static_cast<usize>(got);
            }
            return true;
        }

        int                      fd_;
        usize                    expected_;
        bool                     fifo_     = false;
        unsigned                 threads_  = 1;
        usize                    consumed_ = 0;
        double                   ms_       = 0.0;
        f64                      max_abs_  = 0.0;
        usize                    prefetch_n_ = 0;
        std::unique_ptr<f64[]>   buffer_;
        std::thread              prefetcher_;
        std::mutex               mutex_;
        std::condition_variable  ready_;
        usize                    available_ = 0;
        bool                     failed_    = false;
    };

    /** In-process model tail (--tail-model, ../taylor-tail): a producer thread computes the tail with
     *  ft_tail::TailModel on its own CUDA stream, beside the contraction, into a bounded queue of
     *  host blocks (FT_ERI_TAIL_BUFFER_GB, default 16); the writer adds it chunk by chunk. */
    class TailProducer {
      public:
        TailProducer(const std::filesystem::path& tables, const ft_eri::PlanData& plan, int degree, usize expected,
                     bool shift_on = true)
            : expected_(expected) {
            double gb = 16.0;
            if (const char* env = std::getenv("FT_ERI_TAIL_BUFFER_GB")) gb = std::stod(env);
            cap_ = static_cast<usize>(gb * (1u << 30));
            for (size_t c = 0; c < plan.n_centers(); ++c) {
                const double* x = plan.center(c);
                centers_.push_back({x[0], x[1], x[2]});
            }
            for (size_t o = 0; o < plan.n_orbitals(); ++o) {
                orbitals_.push_back({plan.orbital_center_rows[o], plan.orbital_n[o], plan.orbital_l[o], plan.orbital_m[o],
                                     plan.orbital_alphas[o]});
            }
            options_.k_max  = plan.options.k_max_value();
            options_.degree = degree;
            options_.shift_on = shift_on;
            // the tail's GPU-heavy stage: when ft_eri's output is on the device and the whole tail fits in
            // spare device memory (FT_ERI_TAIL_PRECOMPUTE_GB, default 8; FT_ERI_TAIL_PRECOMPUTE=0 off), it runs
            // straight away into a device buffer, beside ft_eri's contraction, and each output chunk then
            // only needs one device add. Otherwise it waits until ft_eri's contraction is done (first
            // output chunk), so the two never share the device; FT_ERI_TAIL_GATE=0 runs it straight away
            const char* gate = std::getenv("FT_ERI_TAIL_GATE");
            const bool gated = !(gate && std::string_view(gate) == "0");
            const char* pre = std::getenv("FT_ERI_TAIL_PRECOMPUTE");
            allow_precompute_ = !(pre && std::string_view(pre) == "0");
            if (const char* env = std::getenv("FT_ERI_TAIL_PRECOMPUTE_GB")) precompute_gb_ = std::stod(env);
            options_.wait_before_contraction = [this, gated] {
                std::unique_lock lock(mutex_);
                cv_.wait(lock, [&] { return mode_known_ || stop_; });
                if (device_mode_ && allow_precompute_ && !released_ && alloc_buffer()) precompute_ = true;
                decided_ = true;
                cv_.notify_all();
                if (gated && !precompute_) cv_.wait(lock, [&] { return released_ || stop_; });
            };
            // blocks arrive on the device: added into ft_eri's own output chunk (device output), or copied
            // to the host queue (host output); which one is known once ft_eri has sized its output
            options_.device_sink = [this](size_t off, const double* d, size_t count, cudaStream_t stream) {
                device_put(off, d, count, stream);
            };
            thread_ = std::thread([this, tables] { produce(tables); });
        }
        /** where ft_eri keeps its output: set before the first chunk (before the tail's contraction stage) */
        void set_device_mode(bool on) {
            std::lock_guard lock(mutex_);
            device_mode_ = on;
            mode_known_  = true;
            cv_.notify_all();
        }
        [[nodiscard]] bool device_mode() const noexcept { return device_mode_; }

        /** ft_eri's device chunk [begin, begin + n) is complete: let the tail add itself into it, and
         *  wait until it has (main thread, from CudaContraction's device_chunk_hook). */
        void on_device_chunk(usize begin, f64* device, usize n) {
            const auto start = Clock::now();
            std::unique_lock lock(mutex_);
            released_ = true;
            cv_.notify_all();
            cv_.wait(lock, [&] { return decided_ || error_ || finished_; });
            if (precompute_) {  // the whole tail is (being) computed into buf_: add this chunk's part
                cv_.wait(lock, [&] { return finished_ || error_; });
                if (error_) std::rethrow_exception(error_);
                ft_tail::device_add(device, buf_ + begin, n, cudaStreamPerThread);
                if (cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) throw std::runtime_error("tail: device add failed");
                covered_ = consumed_ = begin + n;
                ms_ += since_ms(start);
                return;
            }
            t_begin_ = begin; t_end_ = begin + n; t_ptr_ = device;
            cv_.notify_all();
            cv_.wait(lock, [&] { return covered_ >= t_end_ || error_ || finished_; });
            if (error_) std::rethrow_exception(error_);
            if (covered_ < t_end_) throw std::runtime_error("tail: producer ended before covering the chunk");
            t_ptr_ = nullptr;
            consumed_ = t_end_;
            ms_ += since_ms(start);
        }
        ~TailProducer() {
            {
                std::lock_guard lock(mutex_);
                stop_ = true;
                cv_.notify_all();
            }
            if (thread_.joinable()) thread_.join();
            if (buf_) cudaFree(buf_);
        }
        TailProducer(const TailProducer&)            = delete;
        TailProducer& operator=(const TailProducer&) = delete;

        /** ft_eri's own GPU work is done: let the tail's contraction stage run. */
        void release() {
            std::lock_guard lock(mutex_);
            released_ = true;
            mode_known_ = true;  // host output if never set
            cv_.notify_all();
        }

        /** values + tail[offset, offset + n) into out (in order), on host threads. */
        void add(usize offset, std::span<const f64> values, std::vector<f64>& out) {
            release();
            const auto start = Clock::now();
            if (offset != consumed_) throw std::runtime_error("tail: chunk out of order");
            const usize n = values.size();
            out.resize(n);
            usize done = 0;
            while (done < n) {
                std::unique_lock lock(mutex_);
                cv_.wait(lock, [&] { return !queue_.empty() || finished_ || error_; });
                if (error_) std::rethrow_exception(error_);
                if (queue_.empty()) throw std::runtime_error("tail: producer ended early");
                auto& blk  = queue_.front();
                usize take = std::min(n - done, blk.size() - head_);
                std::memcpy(out.data() + done, blk.data() + head_, take * sizeof(f64));
                head_ += take;
                done += take;
                if (head_ == blk.size()) {
                    queued_ -= blk.size() * sizeof(f64);
                    queue_.pop_front();
                    head_ = 0;
                    cv_.notify_all();
                }
            }
            const unsigned t = n < (usize{1} << 20) ? 1u : std::clamp<unsigned>(std::thread::hardware_concurrency(), 1u, 16u);
            std::vector<f64> maxima(t, 0.0);
            auto work = [&](unsigned k) {
                const usize lo = n * k / t, hi = n * (k + 1) / t;
                f64 m = 0.0;
                for (usize i = lo; i < hi; ++i) {
                    m      = std::max(m, std::abs(out[i]));
                    out[i] += values[i];
                }
                maxima[k] = m;
            };
            if (t == 1) work(0);
            else {
                std::vector<std::thread> pool;
                for (unsigned k = 0; k < t; ++k) pool.emplace_back(work, k);
                for (auto& w : pool) w.join();
            }
            max_abs_ = std::max(max_abs_, *std::max_element(maxima.begin(), maxima.end()));
            consumed_ += n;
            ms_ += since_ms(start);
        }
        /** the tail is complete (the producer thread's model teardown may still be running: it is
         *  joined in the destructor, so it overlaps the output writing) */
        void finish() {
            {
                std::unique_lock lock(mutex_);
                cv_.wait(lock, [&] { return finished_ || error_; });
            }
            if (error_) std::rethrow_exception(error_);
            if ((device_mode_ ? covered_ : consumed_) != expected_) throw std::runtime_error("tail: size does not match the ERIs");
        }
        [[nodiscard]] std::string report() const {
            char line[320];
            std::snprintf(line, sizeof line,
                          "TAIL mode=model(%s) degree=%d count=%zu keys=%zu tail_ms=%.1f (init %.1f spectra %.1f rotate %.1f keys %.1f "
                          "wait %.1f contract %.1f output %.1f) add_ms=%.1f max_abs_tail=%.3e",
                          precompute_ ? "device,early" : device_mode_ ? "device" : "host", options_.degree,
                          static_cast<size_t>(device_mode_ ? covered_ : consumed_), timings_.n_keys, timings_.total_ms + init_ms_, init_ms_,
                          timings_.spectra_ms, timings_.rotate_ms, timings_.keys_ms, timings_.wait_ms, timings_.contract_ms,
                          timings_.output_ms, ms_, max_abs_);
            return line;
        }

      private:
        /** tail thread: add one packed block (device) into the chunk(s) ft_eri exposes, in order. */
        void device_put(size_t off, const double* d, size_t count, cudaStream_t stream) {
            {
                std::unique_lock lock(mutex_);
                cv_.wait(lock, [&] { return mode_known_ || stop_; });
            }
            if (precompute_) {  // into the device buffer; complete once run() has returned (stream synchronised)
                if (cudaMemcpyAsync(buf_ + off, d, count * sizeof(f64), cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
                    throw std::runtime_error("tail: copy into the device buffer failed");
                return;
            }
            if (!device_mode_) {  // host output: through host memory into the queue
                std::vector<f64> blk(count);
                if (cudaMemcpyAsync(blk.data(), d, count * sizeof(f64), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                    cudaStreamSynchronize(stream) != cudaSuccess)
                    throw std::runtime_error("tail: copy to host failed");
                std::unique_lock lock(mutex_);
                cv_.wait(lock, [&] { return queued_ == 0 || queued_ + count * sizeof(f64) <= cap_ || stop_; });
                if (stop_) throw std::runtime_error("tail: stopped");
                queued_ += count * sizeof(f64);
                queue_.push_back(std::move(blk));
                cv_.notify_all();
                return;
            }
            size_t pos = off;
            while (pos < off + count) {
                std::unique_lock lock(mutex_);
                cv_.wait(lock, [&] { return (t_ptr_ != nullptr && pos >= t_begin_ && pos < t_end_) || stop_; });
                if (stop_) throw std::runtime_error("tail: stopped");
                const size_t take = std::min(off + count, t_end_) - pos;
                f64*         dst  = t_ptr_ + (pos - t_begin_);
                lock.unlock();
                ft_tail::device_add(dst, d + (pos - off), take, stream);
                if (cudaStreamSynchronize(stream) != cudaSuccess) throw std::runtime_error("tail: device add failed");
                lock.lock();
                pos += take;
                covered_ = pos;
                cv_.notify_all();
            }
        }

        /** room for the whole tail on the device (beside what ft_eri holds), with 2 GiB to spare? */
        bool alloc_buffer() {
            const usize bytes = expected_ * sizeof(f64);
            if ((double)bytes > precompute_gb_ * (1u << 30)) return false;
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || bytes + (usize{2} << 30) > free_b) return false;
            if (cudaMalloc((void**)&buf_, bytes) != cudaSuccess) { buf_ = nullptr; cudaGetLastError(); return false; }
            return true;
        }

        void produce(const std::filesystem::path& tables) {
            try {
                const auto t0 = Clock::now();
                auto model = std::make_unique<ft_tail::TailModel>(tables.string());
                init_ms_ = since_ms(t0);
                timings_ = model->run(centers_, orbitals_, options_, [](size_t, const double*, size_t) {});
                {
                    std::lock_guard lock(mutex_);
                    finished_ = true;
                    cv_.notify_all();
                }
                const auto t1 = Clock::now();
                model.reset();
                if (std::getenv("FT_TAIL_PROFILE")) std::fprintf(stderr, "  tail teardown %.1f ms\n", since_ms(t1));
            } catch (...) {
                std::lock_guard lock(mutex_);
                error_ = std::current_exception();
                cv_.notify_all();
            }
        }

        std::vector<ft_tail::Center>    centers_;
        std::vector<ft_tail::OrbitalIn> orbitals_;
        ft_tail::Options                options_;
        ft_tail::Timings                timings_;
        double                          init_ms_ = 0.0;
        usize                           expected_, consumed_ = 0, cap_ = 0, queued_ = 0, head_ = 0;
        bool                            device_mode_ = false, mode_known_ = false;
        usize                           t_begin_ = 0, t_end_ = 0, covered_ = 0;
        f64*                            t_ptr_ = nullptr;
        std::deque<std::vector<f64>>    queue_;
        std::mutex                      mutex_;
        std::condition_variable         cv_;
        std::thread                     thread_;
        bool                            finished_ = false, stop_ = false, released_ = false;
        bool                            allow_precompute_ = true, precompute_ = false, decided_ = false;
        double                          precompute_gb_ = 8.0;
        f64*                            buf_ = nullptr;
        std::exception_ptr              error_;
        double                          ms_      = 0.0;
        f64                             max_abs_ = 0.0;
    };

    [[nodiscard]] Arguments parse(int argc, char** argv) {
        if (argc < 2) {
            throw std::runtime_error(
                "usage: ft_eri <plan.json> [-c coefficients.h5] [-o eri.h5] [--values-into result.h5:eri] [--streams S] [--max-columns N] "
                "[--threads T] [--k-chunk N] [--no-profile] [--progress] [--no-pipeline] [--contraction-tolerance E] "
                "[--profile-generation] [--host-moments] [--device-memory-mb M] [--output-chunk-mb M] [--output-host | --output-device] "
                "[--one-centre exact|off] [--two-centre exact|off] [--three-centre exact|off] "
                "[--tail-nodes M] [--tail-beta-cap B] [--tail-scale2 A2] "
                "[--tail-seed N] [--tail-phase P] [--tail-numeric-same-center] [--tail-moment-phase P] "
                "[--tail-k-break-factor F] [--tail-model TABLES.bin [--tail-degree D] [--shift-on true|false]] [--tail TAIL.f64]");
        }
        Arguments arguments;
        arguments.plan = argv[1];
        if (const char* env = std::getenv("FT_ERI_COEFFICIENTS")) {
            arguments.coefficients = env;
        }
        for (int index = 2; index < argc; ++index) {
            const std::string_view flag{argv[index]};
            const auto             next = [&]() -> std::string {
                if (index + 1 >= argc) {
                    throw std::runtime_error(std::string{flag} + " needs a value");
                }
                return argv[++index];
            };
            if (flag == "-c" || flag == "--coefficients") {
                arguments.coefficients = next();
            } else if (flag == "-o" || flag == "--output") {
                arguments.output = next();
            } else if (flag == "--values-into") {
                const std::string target = next();
                const size_t      colon  = target.rfind(':');
                if (colon == std::string::npos || colon == 0 || colon + 1 == target.size()) {
                    throw std::runtime_error("--values-into takes FILE:DATASET");
                }
                arguments.values_file    = target.substr(0, colon);
                arguments.values_dataset = target.substr(colon + 1);
            } else if (flag == "--streams") {
                arguments.streams = std::stoul(next());
            } else if (flag == "--max-columns") {
                arguments.max_columns = std::stoul(next());
            } else if (flag == "--threads") {
                arguments.threads = std::stoul(next());
            } else if (flag == "--k-chunk") {
                arguments.k_chunk = std::stoul(next());
            } else if (flag == "--no-profile") {
                arguments.profile = false;
            } else if (flag == "--progress") {
                arguments.progress = true;
            } else if (flag == "--no-pipeline") {
                arguments.pipeline = false;
            } else if (flag == "--contraction-tolerance") {
                arguments.contraction_tolerance = std::stod(next());
                if (!(arguments.contraction_tolerance >= 0.0)) {
                    throw std::runtime_error("--contraction-tolerance must not be negative");
                }
            } else if (flag == "--profile-generation") {
                arguments.profile_generation = true;
            } else if (flag == "--host-moments") {
                arguments.host_moments = true;
            } else if (flag == "--device-memory-mb") {
                arguments.device_memory_mb = std::stoul(next());
            } else if (flag == "--output-chunk-mb") {
                arguments.output_chunk_mb = std::stoul(next());
            } else if (flag == "--output-host") {
                arguments.output_placement = fourier_sto::CudaContractionOptions::OutputPlacement::Host;
            } else if (flag == "--output-device") {
                arguments.output_placement = fourier_sto::CudaContractionOptions::OutputPlacement::Device;
            } else if (flag == "--one-centre") {
                arguments.one_centre = fourier_sto::parse_one_centre_mode(next());
            } else if (flag == "--two-centre") {
                arguments.two_centre = fourier_sto::parse_two_centre_mode(next());
            } else if (flag == "--three-centre") {
                arguments.three_centre = fourier_sto::parse_three_centre_mode(next());
            } else if (flag == "--tail-nodes") {
                arguments.tail_nodes = std::stoul(next());
            } else if (flag == "--tail-beta-cap") {
                arguments.tail_beta_cap = std::stod(next());
            } else if (flag == "--tail-scale2") {
                arguments.tail_scale2 = std::stod(next());
            } else if (flag == "--tail-seed") {
                arguments.tail_seed = std::stoul(next());
            } else if (flag == "--tail-phase") {
                arguments.tail_phase = std::stod(next());
            } else if (flag == "--tail-numeric-same-center") {
                arguments.tail_numeric_same_center = true;
            } else if (flag == "--tail-moment-phase") {
                arguments.tail_moment_phase = std::stod(next());
            } else if (flag == "--tail-k-break-factor") {
                arguments.tail_k_break_factor = std::stod(next());
            } else if (flag == "--tail-transform") {
                arguments.tail_transform = std::stoi(next());
            } else if (flag == "--tail") {
                arguments.tail = next();
            } else if (flag == "--tail-model") {
                arguments.tail_model = next();
            } else if (flag == "--tail-degree") {
                arguments.tail_degree = std::stoi(next());
            } else if (flag == "--shift-on") {
                const std::string v{next()};
                if (v == "true" || v == "on" || v == "1") arguments.tail_shift_on = true;
                else if (v == "false" || v == "off" || v == "0") arguments.tail_shift_on = false;
                else throw std::runtime_error("--shift-on takes true or false");
            } else {
                throw std::runtime_error("unknown flag: " + std::string{flag});
            }
        }
        if (arguments.coefficients.empty()) {
            throw std::runtime_error("no Legendre coefficient file: pass -c <coefficients.h5> or set FT_ERI_COEFFICIENTS");
        }
        return arguments;
    }

} // namespace

int main(int argc, char** argv) {
    try {
        const Arguments arguments = parse(argc, argv);
        const auto      total_start = Clock::now();

        if (!cudax::runtime_available()) {
            throw std::runtime_error("no CUDA device is visible; ft_eri needs one");
        }
        fourier_sto::cuda::enable_three_centre_device(); // the (AA|BC) pass runs on the GPU too
        const auto info = cudax::device_info();
        std::cout << "device  : " << info.name << " (sm_" << info.compute_major << info.compute_minor << ", "
                  << info.multiprocessors << " SMs, " << info.free_bytes / (1 << 20) << " MiB free)\n";

        const auto             plan_start = Clock::now();
        std::string            warning;
        const ft_eri::PlanData plan = ft_eri::load_plan(arguments.plan.string(), &warning);
        const double           plan_ms = since_ms(plan_start);
        if (!warning.empty()) {
            std::cerr << "warning: " << warning << '\n';
        }
        std::cout << "plan    : " << plan.n_centers() << " centers, " << plan.n_orbitals() << " orbitals, lmax "
                  << plan.options.lmax_value() << ", K " << plan.options.k_max_value() << ", s "
                  << plan.options.k_scale_value() << ", N " << plan.options.k_nodes_value() << "; definition "
                  << plan.definition_sha256.substr(0, 16) << "... (" << plan_ms << " ms)\n";

        // The long-range operator erf(omega r)/r (plan option omega): its momentum factor is below
        // 1e-15 past 12 omega, so no tail is needed, and the exact passes hold for 1/r only.
        const bool long_range   = plan.options.long_range();
        const auto one_centre   = arguments.one_centre.value_or(long_range ? fourier_sto::OneCentreMode::off
                                                                           : fourier_sto::OneCentreMode::exact);
        const auto two_centre   = arguments.two_centre.value_or(long_range ? fourier_sto::TwoCentreMode::off
                                                                           : fourier_sto::TwoCentreMode::exact);
        const auto three_centre = arguments.three_centre.value_or(long_range ? fourier_sto::ThreeCentreMode::off
                                                                             : fourier_sto::ThreeCentreMode::exact);
        if (long_range) {
            if (one_centre != fourier_sto::OneCentreMode::off || two_centre != fourier_sto::TwoCentreMode::off
                || three_centre != fourier_sto::ThreeCentreMode::off) {
                throw std::runtime_error("the exact passes compute 1/r integrals; with omega > 0 they must be off");
            }
            if (arguments.tail_nodes > 0 || !arguments.tail_model.empty() || !arguments.tail.empty()) {
                throw std::runtime_error("the momentum tails are for 1/r; with omega > 0 none is needed or accepted");
            }
            std::cout << "operator: erf(" << plan.options.omega_value() << " r)/r\n";
        }

        if (arguments.tail_nodes > 0 && !arguments.tail_model.empty()) {
            throw std::runtime_error("--tail-nodes and --tail-model are exclusive");
        }
        if (!arguments.tail.empty() && (arguments.tail_nodes > 0 || !arguments.tail_model.empty())) {
            throw std::runtime_error("--tail is exclusive with --tail-nodes and --tail-model");
        }
        // Small job: start the Taylor-model tail right away, so its tables load and its host stages
        // run beside ft_eri's own setup (its device memory is small); large jobs start it after
        // ft_eri's setup, once ft_eri holds its device memory.
        std::unique_ptr<TailProducer> tail_model;
        {
            usize early = 300;
            if (const char* env = std::getenv("FT_ERI_TAIL_EARLY_BASIS")) early = std::stoul(env);
            if (!arguments.tail_model.empty() && plan.n_orbitals() < early) {
                const usize m = plan.n_orbitals() * (plan.n_orbitals() + 1) / 2;
                tail_model = std::make_unique<TailProducer>(arguments.tail_model, plan, arguments.tail_degree, m * (m + 1) / 2,
                                                            arguments.tail_shift_on);
            }
        }

        // ---- the infinite-tail rule (optional) ----
        std::optional<ft_eri::TailRule> tail_rule;
        if (arguments.tail_nodes > 0) {
            ft_eri::TailMap map;
            map.k_match  = plan.options.k_max_value();
            map.beta_cap = arguments.tail_beta_cap;
            map.scale2   = arguments.tail_scale2;
            tail_rule    = ft_eri::TailRule::make(map, static_cast<int>(arguments.tail_nodes), static_cast<int>(arguments.tail_seed));
            std::cout << "tail    : " << tail_rule->n_nodes << " nodes on [K, inf), k in [" << tail_rule->k.front() << ", "
                      << tail_rule->k.back() << "], a^2 " << map.a2() << " (beta_cap " << map.beta_cap << "), seed "
                      << tail_rule->n_seed << ", rule " << tail_rule->sha256().substr(0, 16) << "...\n";
        }
        if (arguments.host_moments && tail_rule) {
            throw std::runtime_error("--host-moments and --tail-nodes cannot be combined");
        }

        ft_eri::AssemblyOptions assembly_options;
        assembly_options.threads       = arguments.threads;
        assembly_options.tail          = tail_rule ? &*tail_rule : nullptr;
        assembly_options.frame_columns = [](const double* directions, size_t n_frames, int lmax, int m_max) {
            return ft_eri::device_frame_rotation_columns(directions, n_frames, lmax, m_max);
        };
        const auto assembly_start = Clock::now();
        const auto assembled      = ft_eri::assemble_cache(plan, assembly_options);
        const double assembly_ms  = since_ms(assembly_start);
        const fourier_sto::PairCache& cache = *assembled.cache;
        // Created as soon as the plan is known: its two-centre evaluation runs on host threads while
        // the GPU generates the payload and contracts. The packed tensor later goes straight from the
        // device, chunk by chunk, into this file.
        std::unique_ptr<fourier_sto::SlotOrderedValues> slot_ordered;
        if (!arguments.values_file.empty()) {
            const auto lut = cache.pairs.pair_index_lut();
            slot_ordered   = std::make_unique<fourier_sto::SlotOrderedValues>(
                arguments.values_file, arguments.values_dataset,
                std::span<const i32>{lut.data_handle(), cache.n_basis() * cache.n_basis()}, cache.n_basis());
        }
        fourier_sto::PackedEriWriter writer{arguments.output, cache,        "cuda", one_centre, two_centre,
                                            three_centre,     std::move(slot_ordered)};
        std::cout << "layouts : " << cache.n_pairs() << " pairs, " << cache.n_components() << " global / "
                  << cache.n_canonical_components() << " canonical components, " << cache.n_blocks() << " blocks, "
                  << cache.frames.size() << " frames, m_max " << cache.frames.m_max() << ", payload "
                  << cache.radial.size_bytes() / (1 << 20) << " MiB (" << assembly_ms << " ms: layouts "
                  << assembled.timings.layout_ms << ", frame columns " << assembled.timings.frames_ms << ", validation "
                  << assembled.timings.validate_ms << ")\n";

        // The contraction plan needs only the assembled layouts; building it here lets
        // the host tail-weight table (threads) overlap the device generation below.
        const auto   contraction_plan_start = Clock::now();
        const auto   contraction_plan       = fourier_sto::build_contraction_plan(cache);
        const double contraction_plan_ms    = since_ms(contraction_plan_start);
        std::future<std::pair<std::vector<double>, double>> tail_rows_future; // (table, its own ms)
        ft_eri::TailMomentOptions        tail_options;
        tail_options.phase_per_panel = arguments.tail_moment_phase;
        tail_options.k_break_factor  = arguments.tail_k_break_factor;
        const auto tail_rows_start   = Clock::now();
        double     tail_rows_wall_ms = 0.0;
        if (tail_rule) {
            tail_rows_future = std::async(std::launch::async, [&] {
                const auto start = Clock::now();
                std::vector<double> rows = ft_eri::tail_weight_table(*tail_rule, contraction_plan.distances.values,
                                                                     2 * static_cast<int>(cache.lmax()), arguments.threads, tail_options);
                return std::make_pair(std::move(rows), since_ms(start));
            });
        }

        ft_eri::GeneratorOptions generator_options;
        generator_options.streams                  = arguments.streams;
        generator_options.max_columns              = arguments.max_columns;
        generator_options.profile                  = arguments.profile_generation;
        generator_options.tail_phase_per_panel     = arguments.tail_phase;
        generator_options.tail_numeric_same_center = arguments.tail_numeric_same_center;
        generator_options.tail_transform           = arguments.tail_transform;
        generator_options.low_exact_same_center    = long_range;
        ft_eri::GeneratorReport generator_report;
        const auto              generate_start = Clock::now();
        cudax::DeviceBuf<f64>   payload = ft_eri::generate_payload(plan, assembled, generator_options, &generator_report);
        const double            generate_ms = since_ms(generate_start);
        std::cout << "generate: " << generate_ms << " ms (prepare " << generator_report.prepare_ms << ", device "
                  << generator_report.device_ms << "); " << generator_report.n_slots << " block slots, "
                  << generator_report.n_units << " GEMM units, scratch " << generator_report.scratch_bytes / (1 << 20)
                  << " MiB on " << generator_options.streams << " streams\n";
        if (long_range) {
            const auto                     exact_start = Clock::now();
            const ft_eri::ExactTailSamples samples     = ft_eri::exact_same_center_low_samples(plan, assembled);
            ft_eri::upload_exact_low_samples(payload, assembled, samples);
            std::cout << "exact same-centre rows: " << samples.components.size() << " components, " << since_ms(exact_start)
                      << " ms host\n";
        }
        double tail_exact_ms = 0.0;
        size_t tail_exact_components = 0;
        if (tail_rule) {
            if (!arguments.tail_numeric_same_center) {
                const auto exact_start = Clock::now();
                const ft_eri::ExactTailSamples samples = ft_eri::exact_same_center_tail_samples(plan, assembled, *tail_rule);
                ft_eri::upload_exact_tail_samples(payload, assembled, samples);
                tail_exact_ms         = since_ms(exact_start);
                tail_exact_components = samples.components.size();
            }
            std::cout << "tail-gen: numerical " << generator_report.tail_blocks << " blocks, n_r max "
                      << generator_report.tail_n_r_max << " (total " << generator_report.tail_n_r_total << "), "
                      << generator_report.tail_device_ms << " ms device (prepare " << generator_report.tail_prepare_ms
                      << "), scratch " << generator_report.tail_scratch_bytes / (1 << 20) << " MiB on "
                      << generator_report.tail_streams << " streams; exact same-centre " << tail_exact_components
                      << " components, " << tail_exact_ms << " ms host"
                      << (arguments.tail_numeric_same_center ? " (numeric same-centre rows requested)" : "") << "\n";
            if (arguments.profile_generation) {
                std::cout << "  tail stages: bessel " << generator_report.tail_bessel_ms << " ms | axial "
                          << generator_report.tail_axial_ms << " ms | projection " << generator_report.tail_projection_ms
                          << " ms | transform " << generator_report.tail_transform_ms << " ms | scatter "
                          << generator_report.tail_scatter_ms << " ms\n";
            }
        }
        if (arguments.profile_generation) {
            std::cout << "  stages: bessel " << generator_report.bessel_ms << " ms | axial " << generator_report.axial_ms
                      << " ms | density " << generator_report.density_ms << " ms | projection "
                      << generator_report.projection_ms << " ms | transform " << generator_report.transform_ms
                      << " ms | scatter " << generator_report.scatter_ms << " ms\n";
        }

        const auto                              coefficients_start = Clock::now();
        const fourier_sto::LegendreCoefficients coefficients{arguments.coefficients};
        const double                            coefficients_ms = since_ms(coefficients_start);

        std::cout << "plan    : " << contraction_plan.tasks.size() << " center tasks, "
                  << contraction_plan.distances.size() << " unique distances, " << contraction_plan.packed_size
                  << " unique ERIs (" << contraction_plan_ms << " ms planning, " << coefficients_ms
                  << " ms coefficients)\n";

        fourier_sto::CudaContractionOptions options;
        if (!arguments.tail_model.empty()) {
            options.device_chunk_hook = [&tail_model](usize begin, f64* device, usize n) {
                if (tail_model && tail_model->device_mode()) tail_model->on_device_chunk(begin, device, n);
            };
        }
        options.k_chunk           = arguments.k_chunk;
        options.profile           = arguments.profile;
        options.progress          = arguments.progress;
        options.pipeline          = arguments.pipeline;
        options.tolerance         = arguments.contraction_tolerance;
        options.moment_threads    = arguments.threads;
        options.output_chunk_values = arguments.output_chunk_mb * (usize{1} << 20) / sizeof(f64);
        options.output_placement    = arguments.output_placement;
        options.device_memory_limit_bytes = arguments.device_memory_mb * (usize{1} << 20);

        ft_eri::DeviceRotationSource rotations(plan, static_cast<int>(cache.lmax()));
        const auto                   setup_start = Clock::now();
        cudax::DeviceBuf<f64>        moments;
        ft_eri::MomentReport         moment_report;
        ft_eri::TailMomentReport     tail_moment_report;
        std::vector<f64>             zero_weights; // empty = the contraction's own Filon weights
        if (tail_rule) {
            auto [tail_rows, tail_rows_ms]      = tail_rows_future.get(); // computed while the device generated
            tail_moment_report.host_ms          = tail_rows_ms;
            tail_rows_wall_ms                   = since_ms(tail_rows_start);
            tail_moment_report.threads          = arguments.threads == 0 ? fourier_sto::effective_hardware_threads() : arguments.threads;
            moments = ft_eri::device_moment_table_with_tail_rows(assembled.grid, contraction_plan.distances.values, 2 * cache.lmax(),
                                                                 tail_rows, static_cast<usize>(tail_rule->n_nodes), &moment_report,
                                                                 &tail_moment_report);
            zero_weights = ft_eri::extended_zero_weights(assembled.grid, &*tail_rule);
        } else if (!arguments.host_moments) {
            moments = ft_eri::device_moment_table(assembled.grid, contraction_plan.distances.values, 2 * cache.lmax(),
                                                  &moment_report);
        }
        const double                 moments_ms = since_ms(setup_start);
        fourier_sto::CudaContraction contraction{cache, coefficients, contraction_plan, options, std::move(payload),
                                                 &rotations, std::move(moments), zero_weights};
        const double                 setup_ms = since_ms(setup_start);
        const auto&                  memory   = contraction.memory_report();
        std::cout << "memory  : payload " << memory.radial_bytes / (1 << 20) << " MiB | tables "
                  << memory.static_bytes / (1 << 20) << " MiB | moments " << memory.moment_bytes / (1 << 20)
                  << " MiB | output "
                  << (memory.host_output
                          ? "on the host (" + std::to_string(contraction_plan.packed_size * sizeof(f64) / (1 << 20)) + " MiB)"
                          : std::to_string((memory.output_bytes + (1 << 20) - 1) / (1 << 20)) + " MiB x "
                                + std::to_string(memory.output_chunks) + " chunk" + (memory.output_chunks == 1 ? "" : "s"))
                  << " | workspaces "
                  << memory.workspace_bytes / (1 << 20) << " MiB in " << memory.workspace_sets << " set(s) | headroom " << memory.remaining_bytes / (1 << 20)
                  << " MiB | k_chunk " << memory.k_chunk << '\n'
                  << "setup   : " << setup_ms << " ms (upload " << contraction.timings().upload_ms << ", moments "
                  << (arguments.host_moments ? contraction.timings().moments_ms : moments_ms) << " on the "
                  << (arguments.host_moments ? "host" : "device") << ")\n";
        if (tail_rule) {
            std::cout << "tail-mom: " << tail_moment_report.n_distances << " distances, " << tail_moment_report.host_ms
                      << " ms host on " << tail_moment_report.threads << " threads (overlapped with the generation; "
                      << tail_rows_wall_ms << " ms from launch to use), merge "
                      << tail_moment_report.merge_ms << " ms, " << tail_moment_report.table_bytes / 1024 << " KiB of tail weights\n";
        }

        // Opened after the device allocations (and the "setup" line: a side-by-side tail process may
        // wait for it before sizing its own memory), before the contraction, so a FIFO's prefetch
        // overlaps the contraction.
        std::cout << std::flush;
        std::unique_ptr<TailStream> tail;
        if (!arguments.tail.empty()) {
            tail = std::make_unique<TailStream>(arguments.tail, contraction_plan.packed_size);
        }
        if (!arguments.tail_model.empty()) {
            if (tail) throw std::runtime_error("--tail and --tail-model are exclusive");
            if (!tail_model) {  // large job: started now that ft_eri holds its device memory
                tail_model = std::make_unique<TailProducer>(arguments.tail_model, plan, arguments.tail_degree,
                                                            contraction_plan.packed_size, arguments.tail_shift_on);
            }
            // where the tail is added. "device" (default, device output only): into ft_eri's output chunk
            // on the device before it is copied out. "host" (FT_ERI_TAIL_MODE=host, or host output):
            // through host memory, slice by slice while the output is written (overlaps the tail's
            // contraction with the writing, but the host adds slow the writer down on mid-size jobs).
            const char* mode = std::getenv("FT_ERI_TAIL_MODE");
            tail_model->set_device_mode(!memory.host_output && !(mode && std::string_view(mode) == "host"));
        }

        // Neither the GPU nor the host ever holds more than one chunk of the tensor.
        double                       write_ms  = 0.0;
        std::vector<f64>             with_tail;
        usize                        tail_slice = usize{32} << 20;  // values per host slice (256 MiB)
        if (const char* env = std::getenv("FT_ERI_TAIL_SLICE_MB")) tail_slice = std::max<usize>(1, std::stoul(env)) << 17;
        const auto                   run_start = Clock::now();
        contraction.run_chunked([&](usize offset, std::span<const f64> values) {
            const auto chunk_start = Clock::now();
            if (tail) {
                tail->add(offset, values, with_tail);
                writer.write(offset, with_tail);
            } else if (tail_model && !tail_model->device_mode()) {
                // slice by slice: each slice waits only for its own part of the tail, so the writing of
                // earlier slices overlaps the tail's contraction of later ones
                for (usize s0 = 0; s0 < values.size(); s0 += tail_slice) {
                    const usize n = std::min(tail_slice, values.size() - s0);
                    tail_model->add(offset + s0, values.subspan(s0, n), with_tail);
                    writer.write(offset + s0, with_tail);
                }
            } else {
                writer.write(offset, values);
            }
            write_ms += since_ms(chunk_start);
        });
        if (tail) {
            tail->finish();
        }
        if (tail_model) {
            tail_model->finish();
        }
        const double run_ms = since_ms(run_start) - write_ms;
        const auto&  timing = contraction.timings();
        std::cout << "contract: " << run_ms << " ms | composite " << timing.composite_ms << " | operator "
                  << timing.operator_ms << " | rotate " << timing.rotate_ms << " | couple " << timing.couple_ms
                  << " | gemm " << timing.gemm_ms << " | transform " << timing.transform_ms << " | scatter "
                  << timing.scatter_ms << (arguments.profile ? "" : " (profiling off)") << "; rotation records: "
                  << rotations.device_records() << " device, " << rotations.host_records() << " host\n";
        const auto& work = contraction.gemm_work();
        std::cout << "gemm    : " << 100.0 * work.flops / work.all_flops << " % of all terms, " << work.gemms
                  << " products (tolerance " << arguments.contraction_tolerance << ", classes "
                  << timing.plan_ms << " ms)\n";

        const auto finish_start = Clock::now();
        writer.finish();
        write_ms += since_ms(finish_start);
        std::cout << "output  : " << arguments.output.string() << " (" << std::filesystem::file_size(arguments.output)
                  << " bytes, " << write_ms << " ms)\n"
                  << "total   : " << since_ms(total_start) << " ms end to end\n"
                  << fourier_sto::one_centre_report(one_centre, writer.one_centre_stats()) << '\n'
                  << fourier_sto::two_centre_report(two_centre, writer.two_centre_stats()) << '\n'
                  << fourier_sto::three_centre_report(three_centre, writer.three_centre_stats()) << '\n';
        if (tail) {
            std::cout << tail->report() << '\n';
        }
        if (tail_model) {
            std::cout << tail_model->report() << '\n';
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "ft_eri: " << error.what() << '\n';
        return 1;
    }
}

#pragma once

/*
 * How many host threads this process can keep busy.
 *
 * std::thread::hardware_concurrency() reports the machine (80 on the
 * development host) and ignores a container's CFS CPU quota — the limit
 * Docker's --cpus imposes (19.2 CPUs on that host). Oversubscribing a quota
 * is not merely useless: the kernel throttles the whole process for the rest
 * of each period, so 80 threads on a 19-CPU quota finish later than 19. Every
 * host thread pool in this project is sized from effective_hardware_threads(),
 * which reads cgroup v2 `cpu.max` or cgroup v1 `cpu.cfs_quota_us` /
 * `cpu.cfs_period_us` and takes the minimum with the hardware count.
 *
 * Never more than kMaxHostThreads. Ubuntu builds OpenBLAS for 64 threads, with 128 work buffers;
 * when more callers are inside it at once it takes buffers from an emergency table, and that
 * corrupts the heap (0.3.26: 256 OpenMP threads calling dgemm crash within seconds, 64 never do).
 */

#include "types.hpp"

namespace fourier_sto {

    /** Most host threads that may call BLAS at the same time. */
    inline constexpr usize kMaxHostThreads = 64;

    /** CPUs this process may use: hardware threads capped by the cgroup CPU quota and kMaxHostThreads (>= 1). */
    [[nodiscard]] usize effective_hardware_threads();

    /** Lowers (never raises) the number of threads of one BLAS call to `threads`; a no-op without OpenBLAS. */
    void limit_blas_threads(usize threads);

    /**
     * Host memory this process can still allocate, in bytes: /proc/meminfo's MemAvailable
     * capped by the cgroup memory limit minus current usage (v2 memory.max/memory.current,
     * v1 memory.limit_in_bytes/memory.usage_in_bytes). 0 when unknown.
     */
    [[nodiscard]] usize available_host_memory_bytes();

    /**
     * Keeps BLAS single-threaded for the lifetime of the object (OpenBLAS's
     * openblas_set_num_threads, resolved weakly so any other BLAS still links
     * and the scope is then a no-op). Two reasons: host thread pools whose
     * threads each call BLAS — an OpenMP-threaded OpenBLAS would otherwise
     * start a thread team per call (19 host threads x 56 BLAS threads on the
     * development host, measured 2x slower than a scalar loop) — and
     * reproducibility: a single-threaded dgemm rounds identically however the
     * caller is threaded, so a moment table equals the per-distance
     * evaluation bit for bit. Scopes nest across threads (first entrant pins,
     * last leaver restores the previous count).
     */
    class SingleThreadedBlasScope {
      public:
        SingleThreadedBlasScope();
        ~SingleThreadedBlasScope();
        SingleThreadedBlasScope(const SingleThreadedBlasScope&)            = delete;
        SingleThreadedBlasScope& operator=(const SingleThreadedBlasScope&) = delete;

      private:
        bool active_ = false;
    };

} // namespace fourier_sto

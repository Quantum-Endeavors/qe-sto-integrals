#include "fourier_sto/threads.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

// OpenBLAS thread controls, weak so that a build against another BLAS (or none) still links.
extern "C" int  openblas_get_num_threads(void) __attribute__((weak));
extern "C" void openblas_set_num_threads(int) __attribute__((weak));

namespace fourier_sto {

    namespace {

        [[nodiscard]] std::optional<f64> read_number(const char* path) {
            std::ifstream file(path);
            f64           value = 0.0;
            if (!file || !(file >> value)) {
                return std::nullopt;
            }
            return value;
        }

        /** The cgroup CPU quota in CPUs, or nullopt when unlimited / unknown. */
        [[nodiscard]] std::optional<f64> cgroup_cpu_quota() {
            // cgroup v2: "max 100000" or "<quota> <period>".
            if (std::ifstream file("/sys/fs/cgroup/cpu.max"); file) {
                std::string quota;
                f64         period = 0.0;
                if (file >> quota >> period && quota != "max" && period > 0.0) {
                    const f64 value = std::stod(quota);
                    return value > 0.0 ? std::optional<f64>{value / period} : std::nullopt;
                }
                return std::nullopt;
            }
            // cgroup v1: -1 means unlimited.
            const auto quota  = read_number("/sys/fs/cgroup/cpu/cpu.cfs_quota_us");
            const auto period = read_number("/sys/fs/cgroup/cpu/cpu.cfs_period_us");
            if (!quota || !period || *quota <= 0.0 || *period <= 0.0) {
                return std::nullopt;
            }
            return *quota / *period;
        }

    } // namespace

    usize effective_hardware_threads() {
        const usize hardware = std::clamp<usize>(std::thread::hardware_concurrency(), 1, kMaxHostThreads);
        const auto  quota    = cgroup_cpu_quota();
        if (!quota) {
            return hardware;
        }
        return std::max<usize>(1, std::min(hardware, static_cast<usize>(std::floor(*quota))));
    }

    void limit_blas_threads(usize threads) {
        if (openblas_get_num_threads == nullptr || openblas_set_num_threads == nullptr) {
            return;
        }
        if (openblas_get_num_threads() > static_cast<int>(threads)) {
            openblas_set_num_threads(static_cast<int>(threads));
        }
    }

    usize available_host_memory_bytes() {
        std::optional<f64> available;
        if (std::ifstream file("/proc/meminfo"); file) {
            std::string key, unit;
            f64         kib = 0.0;
            while (file >> key >> kib >> unit) {
                if (key == "MemAvailable:") {
                    available = kib * 1024.0;
                    break;
                }
            }
        }
        const auto cgroup_room = [](const char* limit_path, const char* usage_path) -> std::optional<f64> {
            std::ifstream limit_file(limit_path);
            std::string   limit;
            if (!limit_file || !(limit_file >> limit) || limit == "max") {
                return std::nullopt;
            }
            const auto usage = read_number(usage_path);
            const f64  value = std::stod(limit);
            if (!usage || value > 1e18) { // v1 reports "unlimited" as ~2^63
                return std::nullopt;
            }
            return std::max(0.0, value - *usage);
        };
        auto room = cgroup_room("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current");
        if (!room) {
            room = cgroup_room("/sys/fs/cgroup/memory/memory.limit_in_bytes",
                               "/sys/fs/cgroup/memory/memory.usage_in_bytes");
        }
        if (available && room) {
            return static_cast<usize>(std::min(*available, *room));
        }
        return static_cast<usize>(available ? *available : room ? *room : 0.0);
    }

    namespace {
        // Scopes nest and may be entered from several threads at once (the moment
        // table's pool threads each enter one inside the pool's own): the first
        // entrant pins, the last leaver restores, so a concurrent scope never
        // re-enables threading under another's feet.
        std::mutex blas_scope_mutex;
        int        blas_scope_depth = 0;
        int        blas_scope_saved = 0;
    } // namespace

    SingleThreadedBlasScope::SingleThreadedBlasScope() {
        if (openblas_get_num_threads == nullptr || openblas_set_num_threads == nullptr) {
            return;
        }
        const std::lock_guard<std::mutex> lock(blas_scope_mutex);
        if (blas_scope_depth++ == 0) {
            blas_scope_saved = openblas_get_num_threads();
            openblas_set_num_threads(1);
        }
        active_ = true;
    }

    SingleThreadedBlasScope::~SingleThreadedBlasScope() {
        if (!active_) {
            return;
        }
        const std::lock_guard<std::mutex> lock(blas_scope_mutex);
        if (--blas_scope_depth == 0 && blas_scope_saved > 0) {
            openblas_set_num_threads(blas_scope_saved);
        }
    }

} // namespace fourier_sto

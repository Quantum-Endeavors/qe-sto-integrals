#pragma once

/*
 * CUDA-free runtime queries. Consumers that must build and link without CUDA
 * headers (tests, benchmarks, backend selection) include this; the
 * implementations live inside the cudax CUDA library.
 */

#include "types.hpp"

#include <string>

namespace cudax {

    /** True when at least one CUDA device is visible to this process. */
    [[nodiscard]] bool runtime_available() noexcept;

    /** Identity and memory state of the active CUDA device. */
    struct DeviceInfo {
        std::string name;
        int         compute_major    = 0;
        int         compute_minor    = 0;
        int         multiprocessors  = 0;
        usize       free_bytes       = 0;
        usize       total_bytes      = 0;
    };

    /** Query device 0 — the only device the single-stream backend uses. */
    [[nodiscard]] DeviceInfo device_info();

    /** From now on, device memory is overwritten with zeros before it is freed. */
    void clear_device_memory_on_free() noexcept;

} // namespace cudax

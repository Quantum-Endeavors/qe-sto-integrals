#include "cudax/check.cuh"
#include "cudax/device_buf.cuh"
#include "cudax/runtime.hpp"

#include <cuda_runtime.h>

namespace cudax {

    bool runtime_available() noexcept {
        int count = 0;
        return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
    }

    DeviceInfo device_info() {
        cudaDeviceProp properties{};
        CUDAX_CHECK(cudaGetDeviceProperties(&properties, 0));

        usize free_bytes  = 0;
        usize total_bytes = 0;
        CUDAX_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));

        return DeviceInfo{
            .name            = properties.name,
            .compute_major   = properties.major,
            .compute_minor   = properties.minor,
            .multiprocessors = properties.multiProcessorCount,
            .free_bytes      = free_bytes,
            .total_bytes     = total_bytes,
        };
    }

    void clear_device_memory_on_free() noexcept { clear_freed_memory = true; }

} // namespace cudax

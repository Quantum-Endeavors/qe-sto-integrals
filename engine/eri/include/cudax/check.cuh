#pragma once

/*
 * Error checking for CUDA runtime calls. CUDA-runtime-including header;
 * compiles under nvcc and plain host compilers alike (the CUDA include
 * directories come transitively from the cudax link target). TUs that must
 * stay free of CUDA headers use cudax/runtime.hpp instead.
 */

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace cudax {

    /** Throw std::runtime_error when a CUDA runtime call did not succeed. */
    inline void check(cudaError_t status, const char* expression) {
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string{"CUDA error "} + cudaGetErrorName(status) + " ("
                                     + cudaGetErrorString(status) + ") from " + expression);
        }
    }

} // namespace cudax

#define CUDAX_CHECK(expression) ::cudax::check((expression), #expression)

#pragma once

#include "sto_dft/host_threads.hpp"
#include "sto_dft/matrix_builder.hpp"

#include <cstdio>
#include <string_view>

#ifdef STO_DFT_HAVE_CUDA
#include "cudax/runtime.hpp"
#endif

/** Limits the threads and sets the backend from a test argument; false = this machine cannot run it (skip, exit 77). */
inline bool select_backend(std::string_view name, sto_dft::BuilderOptions& options) {
    sto_dft::limit_host_threads();
    options.backend = name == "cuda" ? sto_dft::Backend::cuda : sto_dft::Backend::host;
    if (options.backend == sto_dft::Backend::host) return true;
#ifdef STO_DFT_HAVE_CUDA
    if (cudax::runtime_available()) return true;
#endif
    std::puts("skipped: no CUDA device");
    return false;
}

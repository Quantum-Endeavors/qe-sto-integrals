#pragma once

#include "sto_core/builder.hpp"
#include "sto_core/config.hpp"
#include "sto_core/plan.hpp"

namespace sto_core {

// True iff a working CUDA device is present (cudaGetDeviceCount() > 0).
bool cuda_available();

// V_ne and the dipoles as cuBLAS DGEMMs over device-generated grid
// batches, S and T in closed form on the host (builder_internal.hpp). Requires cuda_available().
CoreMatrices build_core_matrices_cuda(const PlanData& data, const CoreMatrixOptions& options);

} // namespace sto_core

#pragma once

#include "sto_core/builder.hpp"
#include "sto_core/config.hpp"
#include "sto_core/plan.hpp"

namespace sto_core {

// True iff a working CUDA device is present (cudaGetDeviceCount() > 0).
bool cuda_available();

// Becke-quadrature S/T/V_ne/dipoles accumulated as cuBLAS DGEMMs over device-generated grid
// batches, then the host-side exact overwrites (builder_internal.hpp). Requires cuda_available().
CoreMatrices build_core_matrices_cuda(const PlanData& data, const CoreMatrixOptions& options);

} // namespace sto_core

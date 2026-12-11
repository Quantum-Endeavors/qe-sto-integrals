#pragma once

#include <string>

#include "sto_core/builder.hpp"
#include "sto_core/plan.hpp"

namespace sto_core {

// Writes S/H_core/T/V_ne plus the geometry/basis arrays, matching the
// Python package's HDF5 schema closely enough for a direct h5py diff
// (format_name/format_version/metadata_json attrs; same dataset names).
void write_hdf5(const std::string& path, const CoreMatrices& matrices, const PlanData& data);

} // namespace sto_core

#pragma once

#include <nlohmann/json_fwd.hpp>
#include <string>
#include <vector>

#include "sto_core/config.hpp"

namespace sto_core {

// Validated numeric representation of a plan's geometry and basis
// (docs/plan-format.md): centers (element =
// nuclear charge Z, bohr coordinates) and orbitals (n, l, m, alpha, in
// orbital_index order 0..N-1).
struct PlanData {
    std::vector<int> center_ids;
    std::vector<int> center_elements;
    std::vector<double> center_coordinates; // flattened (n_centers, 3), row-major

    std::vector<int> orbital_center_rows;
    std::vector<int> orbital_n;
    std::vector<int> orbital_l;
    std::vector<int> orbital_m;
    std::vector<double> orbital_alphas;
    std::vector<double> orbital_norms;

    std::string definition_sha256; // not computed in this port; left empty

    int n_centers() const { return static_cast<int>(center_ids.size()); }
    int n_orbitals() const { return static_cast<int>(orbital_n.size()); }
};

PlanData parse_plan(const nlohmann::json& plan, const CoreMatrixOptions& options);

} // namespace sto_core

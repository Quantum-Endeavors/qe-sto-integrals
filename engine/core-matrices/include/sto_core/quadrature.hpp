#pragma once

#include <vector>

#include "sto_core/config.hpp"
#include "sto_core/plan.hpp"

namespace sto_core {

struct RadialGrid {
    std::vector<double> nodes;   // ascending, bohr
    std::vector<double> weights; // for dr; the volume element's r^2 is not included
};

// Gauss-Legendre panels around atom `home` that follow the integrand: narrow at the nucleus
// (set by the atom's tightest function), doubling to a constant width through the molecule (set by
// the nearest neighbour, whose partition boundary has to be resolved), and growing in the tail.
RadialGrid atom_radial_grid(const PlanData& data, int home, const CoreMatrixOptions& options);

} // namespace sto_core

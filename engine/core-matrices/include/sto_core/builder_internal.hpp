#pragma once

// Host-side pieces of the build (builder.cpp), used by gpu_builder_cuda.cu.

#include <vector>

#include "sto_core/builder.hpp"
#include "sto_core/config.hpp"
#include "sto_core/plan.hpp"

namespace sto_core {

double molecule_r_max(const PlanData& data, const CoreMatrixOptions& options);

// (n_centers, n_centers) distances, flattened. Throws std::invalid_argument when two centers coincide.
std::vector<double> center_separations(const PlanData& data);

// Overwrites same-center S/T entries with exact closed-form values in place;
// returns how many pairs (upper triangle, including the diagonal) were
// corrected. See same_center.hpp for the formulas.
int apply_same_center_corrections(std::vector<double>& S, std::vector<double>& T, const PlanData& data);

// What the grid pass adds up, sum_p w f(p) phi_mu phi_nu for f = 1, the nuclear potential and x, y, z.
// (n, n) each; symmetric up to rounding.
struct GridSums {
    std::vector<double> S, V, D[3];
    std::vector<double> VL; // sum_p w V phi_mu lap(phi_nu), not symmetric; empty unless options.x2c
};

// The matrices from the grid sums. S and T come from the closed forms alone. For same-center pairs
// <mu|x_k|nu> = X_k <mu|nu> + <mu|x_k - X_k|nu> takes the exact overlap in its first term, so the
// dipole does not carry the grid's overlap error times |R|.
//
// W follows from integrating by parts twice, with lap(V) = 4 pi sum_A Z_A delta(r - R_A):
//   <grad mu|V|grad nu> = 1/2 int V [lap(mu nu) - mu lap(nu) - nu lap(mu)]
//                       = 2 pi sum_A Z_A mu(R_A) nu(R_A) - 1/2 int V [mu lap(nu) + nu lap(mu)],
// so it takes one more sum over the grid, not three, and no gradients.
CoreMatrices finish_core_matrices(const GridSums& sums, const PlanData& data, const CoreMatrixOptions& options);

} // namespace sto_core

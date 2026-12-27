#pragma once

// Host-side pieces of the build (builder.cpp), used by gpu_builder_cuda.cu.

#include <vector>

#include "sto_core/config.hpp"
#include "sto_core/plan.hpp"

namespace sto_core {

double molecule_r_max(const PlanData& data, const CoreMatrixOptions& options);
// The molecule's largest exponent: what radial_grid refines the innermost panel for.
double molecule_alpha_max(const PlanData& data);

// Overwrites same-center S/T entries with exact closed-form values in place;
// returns how many pairs (upper triangle, including the diagonal) were
// corrected. See same_center.hpp for the formulas.
int apply_same_center_corrections(std::vector<double>& S, std::vector<double>& T, const PlanData& data);

// Turns the raw quadrature sums sum_p w x_k phi_mu phi_nu into result.dipole_{x,y,z}:
// symmetrized like S, then for same-center pairs <mu|x_k|nu> = X_k <mu|nu> +
// <mu|x_k - X_k|nu> gets the exact overlap in its first term (S_exact - S_quad added
// times the center coordinate), so the dipole inherits the same-center overwrite's
// accuracy instead of the quadrature's overlap error times |R|.
void finish_dipole_matrices(const std::vector<double> (&raw)[3], const std::vector<double>& S_quad,
                            const std::vector<double>& S_exact, const PlanData& data, CoreMatrices& result);

} // namespace sto_core

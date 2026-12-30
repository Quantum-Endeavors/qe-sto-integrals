// Host-side pieces of the core-matrix build: the grid extent, and what turns the sums over the grid
// into the matrices (closed-form S and T, the dipole's same-centre correction).

#include "sto_core/builder.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numbers>
#include <stdexcept>

#include "sto_core/builder_internal.hpp"
#include "sto_core/grid_math.hpp"
#include "sto_core/same_center.hpp"
#include "sto_core/two_center.hpp"

namespace sto_core {

double molecule_r_max(const PlanData& data, const CoreMatrixOptions& options) {
    double alpha_min = *std::min_element(data.orbital_alphas.begin(), data.orbital_alphas.end());
    double max_span = 0.0;
    int nc = data.n_centers();
    if (nc > 1) {
        for (int i = 0; i < nc; ++i) {
            for (int j = 0; j < nc; ++j) {
                double dx = data.center_coordinates[3 * i + 0] - data.center_coordinates[3 * j + 0];
                double dy = data.center_coordinates[3 * i + 1] - data.center_coordinates[3 * j + 1];
                double dz = data.center_coordinates[3 * i + 2] - data.center_coordinates[3 * j + 2];
                max_span = std::max(max_span, std::sqrt(dx * dx + dy * dy + dz * dz));
            }
        }
    }
    return max_span + options.tail_exponent / alpha_min;
}

std::vector<double> center_separations(const PlanData& data) {
    const int n = data.n_centers();
    const double* xyz = data.center_coordinates.data();
    std::vector<double> out(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            const double d = std::hypot(xyz[3 * i] - xyz[3 * j], xyz[3 * i + 1] - xyz[3 * j + 1], xyz[3 * i + 2] - xyz[3 * j + 2]);
            if (d == 0.0) throw std::invalid_argument("two centers have the same coordinates");
            out[static_cast<size_t>(i) * n + j] = d;
        }
    }
    return out;
}

int apply_same_center_corrections(std::vector<double>& S, std::vector<double>& T, const PlanData& data) {
    int n = data.n_orbitals();
    std::map<int, std::vector<int>> by_center;
    for (int orb = 0; orb < n; ++orb) {
        by_center[data.orbital_center_rows[orb]].push_back(orb);
    }

    int corrected = 0;
    for (const auto& [center, orbitals] : by_center) {
        for (size_t i = 0; i < orbitals.size(); ++i) {
            int mu = orbitals[i];
            for (size_t j = i; j < orbitals.size(); ++j) {
                int nu = orbitals[j];
                double s_val = same_center_overlap(
                    data.orbital_n[mu], data.orbital_l[mu], data.orbital_m[mu], data.orbital_alphas[mu], data.orbital_norms[mu],
                    data.orbital_n[nu], data.orbital_l[nu], data.orbital_m[nu], data.orbital_alphas[nu], data.orbital_norms[nu]
                );
                double t_val = same_center_kinetic(
                    data.orbital_n[mu], data.orbital_l[mu], data.orbital_m[mu], data.orbital_alphas[mu], data.orbital_norms[mu],
                    data.orbital_n[nu], data.orbital_l[nu], data.orbital_m[nu], data.orbital_alphas[nu], data.orbital_norms[nu]
                );
                S[static_cast<size_t>(mu) * n + nu] = s_val;
                S[static_cast<size_t>(nu) * n + mu] = s_val;
                T[static_cast<size_t>(mu) * n + nu] = t_val;
                T[static_cast<size_t>(nu) * n + mu] = t_val;
                ++corrected;
            }
        }
    }
    return corrected;
}

CoreMatrices finish_core_matrices(const GridSums& sums, const PlanData& data, const CoreMatrixOptions& options) {
    const int n = data.n_orbitals();
    const size_t nn = static_cast<size_t>(n) * n;
    CoreMatrices result;
    result.n = n;
    result.r_max = molecule_r_max(data, options);
    result.S.assign(nn, 0.0);
    result.T.assign(nn, 0.0);
    apply_same_center_corrections(result.S, result.T, data);
    apply_two_center_overlap_kinetic(result.S, result.T, data);

    const auto symmetrized = [n](const std::vector<double>& m, size_t i, size_t j) { return 0.5 * (m[i * n + j] + m[j * n + i]); };
    std::vector<double>* dipole[3] = {&result.dipole_x, &result.dipole_y, &result.dipole_z};
    for (std::vector<double>* m : {&result.V_ne, &result.H_core, dipole[0], dipole[1], dipole[2]}) m->resize(nn);
    for (int i = 0; i < n; ++i) {
        const int center = data.orbital_center_rows[i];
        for (int j = 0; j < n; ++j) {
            const size_t at = static_cast<size_t>(i) * n + j;
            result.V_ne[at] = symmetrized(sums.V, i, j);
            result.H_core[at] = result.T[at] + result.V_ne[at];
            const double missing = center == data.orbital_center_rows[j] ? result.S[at] - symmetrized(sums.S, i, j) : 0.0;
            for (int k = 0; k < 3; ++k) {
                (*dipole[k])[at] = symmetrized(sums.D[k], i, j) + data.center_coordinates[3 * center + k] * missing;
            }
        }
    }
    if (options.x2c) {
        const std::vector<OrbitalParams> orbitals = orbital_params(data);
        std::vector<double> at_nucleus(n);
        result.W.resize(nn);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) result.W[static_cast<size_t>(i) * n + j] = -symmetrized(sums.VL, i, j);
        }
        for (int c = 0; c < data.n_centers(); ++c) {
            const double* xyz = &data.center_coordinates[3 * c];
            for (int i = 0; i < n; ++i) at_nucleus[i] = orbital_value(orbitals[i], xyz[0], xyz[1], xyz[2]);
            const double factor = 2.0 * std::numbers::pi * data.center_elements[c];
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) result.W[static_cast<size_t>(i) * n + j] += factor * at_nucleus[i] * at_nucleus[j];
            }
        }
    }
    return result;
}

} // namespace sto_core

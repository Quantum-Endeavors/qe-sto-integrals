// Host-side pieces of the core-matrix build: the grid extent and the exact overwrites applied
// to the GPU quadrature (same-centre and two-centre S/T, the dipole's same-centre correction).

#include "sto_core/builder.hpp"

#include <algorithm>
#include <cmath>
#include <map>

#include "sto_core/builder_internal.hpp"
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

double molecule_alpha_max(const PlanData& data) {
    return *std::max_element(data.orbital_alphas.begin(), data.orbital_alphas.end());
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

void finish_dipole_matrices(const std::vector<double> (&raw)[3], const std::vector<double>& S_quad,
                            const std::vector<double>& S_exact, const PlanData& data, CoreMatrices& result) {
    const int n = data.n_orbitals();
    const size_t nn = static_cast<size_t>(n) * n;
    std::vector<double>* out[3] = {&result.dipole_x, &result.dipole_y, &result.dipole_z};
    for (int k = 0; k < 3; ++k) {
        std::vector<double>& d = *out[k];
        d.assign(nn, 0.0);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                size_t a = static_cast<size_t>(i) * n + j;
                size_t b = static_cast<size_t>(j) * n + i;
                d[a] = 0.5 * (raw[k][a] + raw[k][b]);
                int c = data.orbital_center_rows[i];
                if (c == data.orbital_center_rows[j]) d[a] += data.center_coordinates[3 * c + k] * (S_exact[a] - S_quad[a]);
            }
        }
    }
}

} // namespace sto_core

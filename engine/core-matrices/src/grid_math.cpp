#include "sto_core/grid_math.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <tuple>

namespace sto_core {

std::vector<OrbitalParams> orbital_params(const PlanData& data) {
    std::vector<OrbitalParams> out(data.n_orbitals());
    for (int i = 0; i < data.n_orbitals(); ++i) {
        OrbitalParams& o = out[i];
        const double* center = &data.center_coordinates[3 * data.orbital_center_rows[i]];
        o.cx = center[0];
        o.cy = center[1];
        o.cz = center[2];
        o.alpha = data.orbital_alphas[i];
        o.norm = data.orbital_norms[i];
        o.n = data.orbital_n[i];
        o.l = data.orbital_l[i];
        const int m = data.orbital_m[i];
        o.abs_m = std::abs(m);
        o.m_sign = (m > 0) - (m < 0);
        double coef = std::sqrt((2.0 * o.l + 1.0) / (4.0 * std::numbers::pi)
                                * std::exp(std::lgamma(o.l - o.abs_m + 1.0) - std::lgamma(o.l + o.abs_m + 1.0)));
        if (m != 0) coef *= std::numbers::sqrt2 * (o.abs_m % 2 == 0 ? 1.0 : -1.0);
        o.ylm_coef = coef;
    }
    return out;
}

std::vector<ShellBound> shell_bounds(const PlanData& data) {
    std::vector<ShellBound> out;
    for (int i = 0; i < data.n_orbitals(); ++i) {
        out.push_back({data.orbital_center_rows[i], data.orbital_n[i], data.orbital_l[i], data.orbital_alphas[i],
                       data.orbital_norms[i] * std::sqrt((2.0 * data.orbital_l[i] + 1.0) / (4.0 * std::numbers::pi))});
    }
    const auto key = [](const ShellBound& s) { return std::tie(s.center, s.n, s.l, s.alpha, s.norm); };
    std::ranges::sort(out, {}, key);
    const auto repeated = std::ranges::unique(out, {}, key);
    out.erase(repeated.begin(), repeated.end());
    return out;
}

} // namespace sto_core

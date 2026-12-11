// Validates sto_core::two_center_overlap_kinetic / apply_two_center_overlap_kinetic.
//
// Reference values: an independent converged quadrature in the pair's prolate spheroidal
// coordinates (exp-sinh in xi, tanh-sinh in eta, trapezoid in phi), with the orbitals evaluated
// by the Python package's sto.evaluate_orbitals / evaluate_orbitals_laplacian; refining that
// quadrature moves every value by < 2e-14. Cases: tilted axes, a tight core, d and f
// functions, iodine-like n = 5 shells, n = l + 2 (the kinetic r_B^-1 term), equal exponents
// (q = 0), a long distance, an axis along -z, and an element that vanishes by symmetry.

#include "sto_core/two_center.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

namespace {

double norm(int n, double zeta) { return std::pow(2.0 * zeta, n + 0.5) / std::sqrt(std::tgamma(2.0 * n + 1.0)); }

struct Case {
    int na, la, ma;
    double za, ra[3];
    int nb, lb, mb;
    double zb, rb[3];
    double expected_s, expected_t;
};

std::vector<Case> cases = {
    {1,0,0,1.24,{0.3,-0.2,0.1}, 2,1,1,1.25,{1.1,1.4,0.9}, -0.2352500605890921, -0.1261018813400443}, // refinement moves S 3e-15, T 7e-16
    {1,0,0,5.1,{0.0,0.0,0.0}, 3,2,-2,2.0,{1.2,-1.5,1.1}, -0.12180279525238057, -0.10669331195355167}, // refinement moves S 4e-15, T 2e-15
    {3,2,1,1.78,{0.2,0.4,-0.3}, 3,2,-1,1.78,{-1.9,1.3,0.8}, 0.09710908797630455, 0.06483424598346034}, // refinement moves S 9e-16, T 5e-15
    {3,2,2,2.2,{0.0,0.0,0.0}, 2,1,0,1.6,{0.0,0.0,2.6}, 2.6359665318553827e-17, 1.9888333601530972e-18}, // refinement moves S 4e-19, T 2e-19
    {2,0,0,1.9,{0.5,0.5,0.5}, 3,1,-1,0.9,{2.4,-0.7,1.9}, 0.23655870040315943, 0.06342418330145058}, // refinement moves S 5e-15, T 1e-15
    {4,3,2,3.3,{0.1,0.2,0.3}, 1,0,0,0.69,{1.3,2.2,1.9}, -0.01662499053372203, -0.016134607613915972}, // refinement moves S 6e-16, T 7e-16
    {5,3,-3,6.9,{0.0,0.1,-0.1}, 4,3,1,2.6,{-0.8,2.1,1.7}, -0.027734200073732715, -0.05688754511502799}, // refinement moves S 4e-16, T 9e-16
    {5,0,0,2.95,{0.0,0.0,0.0}, 2,1,-1,1.1,{0.4,-1.2,3.0}, 0.186088053260867, 0.053055318880782826}, // refinement moves S 3e-15, T 2e-16
    {2,1,1,1.0,{0.0,0.0,0.0}, 2,1,1,1.0,{8.0,-6.0,5.0}, -0.007445491432635318, 0.0008499296784392045}, // refinement moves S 1e-16, T 3e-17
    {1,0,0,0.8,{1.0,0.0,0.0}, 4,2,0,1.3,{1.0,0.0,-1.7}, 0.2298806252344449, 0.14296926315365627}, // refinement moves S 2e-14, T 1e-14
};

} // namespace

int main() {
    int failures = 0;
    for (const auto& c : cases) {
        double s, t, s2, t2;
        sto_core::two_center_overlap_kinetic(c.na, c.la, c.ma, c.za, norm(c.na, c.za), c.ra, c.nb, c.lb, c.mb, c.zb,
                                             norm(c.nb, c.zb), c.rb, s, t);
        // Swapped order: S is symmetric, and so is T (hermiticity of the kinetic operator).
        sto_core::two_center_overlap_kinetic(c.nb, c.lb, c.mb, c.zb, norm(c.nb, c.zb), c.rb, c.na, c.la, c.ma, c.za,
                                             norm(c.na, c.za), c.ra, s2, t2);
        const double tol_s = 1e-13 + 1e-12 * std::abs(c.expected_s), tol_t = 1e-13 + 1e-12 * std::abs(c.expected_t);
        if (std::abs(s - c.expected_s) > tol_s || std::abs(t - c.expected_t) > tol_t || std::abs(s2 - s) > tol_s
            || std::abs(t2 - t) > tol_t) {
            std::printf("FAIL (%d,%d,%d,%g)-(%d,%d,%d,%g): S %.16g exp %.16g swapped %.16g; T %.16g exp %.16g swapped %.16g\n",
                        c.na, c.la, c.ma, c.za, c.nb, c.lb, c.mb, c.zb, s, c.expected_s, s2, t, c.expected_t, t2);
            ++failures;
        }
    }

    // apply_two_center_overlap_kinetic: a three-center plan with full shells, compared entry by
    // entry with the single-pair function; same-center entries are left alone.
    sto_core::PlanData data;
    data.center_ids = {0, 1, 2};
    data.center_elements = {8, 1, 6};
    data.center_coordinates = {0.0, 0.0, 0.0, 1.4, 1.1, -0.2, -1.0, 0.3, 2.2};
    auto add_shell = [&](int center, int n, int l, double zeta) {
        for (int m = -l; m <= l; ++m) {
            data.orbital_center_rows.push_back(center);
            data.orbital_n.push_back(n);
            data.orbital_l.push_back(l);
            data.orbital_m.push_back(m);
            data.orbital_alphas.push_back(zeta);
            data.orbital_norms.push_back(norm(n, zeta));
        }
    };
    add_shell(0, 1, 0, 7.66);
    add_shell(0, 2, 1, 2.25);
    add_shell(0, 3, 2, 2.0);
    add_shell(1, 1, 0, 1.24);
    add_shell(1, 2, 1, 1.0);
    add_shell(2, 4, 3, 2.5);
    const int n = data.n_orbitals();
    std::vector<double> S(static_cast<size_t>(n) * n, -7.0), T(static_cast<size_t>(n) * n, -7.0);
    const long written = sto_core::apply_two_center_overlap_kinetic(S, T, data);
    long expected_written = 0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            const int ci = data.orbital_center_rows[i], cj = data.orbital_center_rows[j];
            const size_t ij = static_cast<size_t>(i) * n + j;
            if (ci == cj) {
                if (S[ij] != -7.0 || T[ij] != -7.0) {
                    std::printf("FAIL same-center entry (%d,%d) was overwritten\n", i, j);
                    ++failures;
                }
                continue;
            }
            if (ci < cj) ++expected_written;
            double s, t;
            sto_core::two_center_overlap_kinetic(
                data.orbital_n[i], data.orbital_l[i], data.orbital_m[i], data.orbital_alphas[i], data.orbital_norms[i],
                &data.center_coordinates[3 * ci], data.orbital_n[j], data.orbital_l[j], data.orbital_m[j],
                data.orbital_alphas[j], data.orbital_norms[j], &data.center_coordinates[3 * cj], s, t);
            if (std::abs(S[ij] - s) > 1e-14 || std::abs(T[ij] - t) > 1e-13) {
                std::printf("FAIL apply (%d,%d): S %.16g vs %.16g, T %.16g vs %.16g\n", i, j, S[ij], s, T[ij], t);
                ++failures;
            }
        }
    }
    if (written != expected_written) {
        std::printf("FAIL apply wrote %ld entries, expected %ld\n", written, expected_written);
        ++failures;
    }

    if (failures > 0) {
        std::printf("%d check(s) FAILED\n", failures);
        return 1;
    }
    std::printf("All two-center checks passed (%zu cases, %ld applied entries).\n", cases.size(), written);
    return 0;
}

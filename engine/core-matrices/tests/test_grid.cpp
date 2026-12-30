// The grid pass (V_ne and the dipoles). `test_grid host` runs it on the host with the functions the
// GPU uses, `test_grid cuda` runs the GPU build (exit status 77 without a GPU):
//  - two atoms, one with a very tight core: every entry against closed forms;
//  - a bent three-atom molecule: V_ne against values on which two calculations with different
//    partitions (Becke's polynomial, four times, and this one) and finer grids agree to 3e-14, and W
//    against Gaussian expansions of the orbitals;
//  - one heavy atom: V_ne and W against closed forms.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string_view>
#include <vector>

#ifdef STO_CORE_HAVE_CUDA
#include "sto_core/gpu_builder.hpp"
#endif
#include "host_builder.hpp"
#include "sto_core/two_center.hpp"

using namespace sto_core;

namespace {

struct Orbital {
    int center, n, l, m;
    double alpha;
};

double radial_norm(int n, double alpha) { return std::exp(0.5 * ((2.0 * n + 1.0) * std::log(2.0 * alpha) - std::lgamma(2.0 * n + 1.0))); }

PlanData make_plan(const std::vector<int>& elements, const std::vector<double>& xyz, const std::vector<Orbital>& orbitals) {
    PlanData data;
    for (std::size_t c = 0; c < elements.size(); ++c) data.center_ids.push_back(static_cast<int>(c));
    data.center_elements = elements;
    data.center_coordinates = xyz;
    for (const Orbital& o : orbitals) {
        data.orbital_center_rows.push_back(o.center);
        data.orbital_n.push_back(o.n);
        data.orbital_l.push_back(o.l);
        data.orbital_m.push_back(o.m);
        data.orbital_alphas.push_back(o.alpha);
        data.orbital_norms.push_back(radial_norm(o.n, o.alpha));
    }
    return data;
}

using Builder = CoreMatrices (*)(const PlanData&, const CoreMatrixOptions&);

double overlap(const Orbital& a, const Orbital& b, const std::vector<double>& xyz) {
    double s = 0.0, t = 0.0;
    two_center_overlap_kinetic(a.n, a.l, a.m, a.alpha, radial_norm(a.n, a.alpha), &xyz[3 * a.center],
                               b.n, b.l, b.m, b.alpha, radial_norm(b.n, b.alpha), &xyz[3 * b.center], s, t);
    return s;
}

// <a|1/r_A|b> with a on A: one power of r less in a.
double attraction_to_own(Orbital a, const Orbital& b, const std::vector<double>& xyz) {
    const double ratio = radial_norm(a.n, a.alpha) / radial_norm(a.n - 1, a.alpha);
    --a.n;
    return ratio * overlap(a, b, xyz);
}

bool report(const char* what, double worst, double tolerance) {
    std::printf("%s %s: largest error %.1e (allowed %.1e)\n", worst <= tolerance ? "ok  " : "FAIL", what, worst, tolerance);
    return worst <= tolerance;
}

// s functions, plus p and d functions with n > l + 1 so that r^-1 times them is still an STO.
bool two_atoms(Builder build) {
    const std::vector<int> z = {53, 1};
    const std::vector<double> xyz = {0.3, -0.2, 0.1, 0.9, 0.8, 1.9};
    const std::vector<Orbital> f = {{0, 2, 0, 0, 300.0}, {0, 2, 0, 0, 25.0}, {0, 2, 0, 0, 1.1}, {0, 3, 1, -1, 6.0}, {0, 3, 1, 1, 1.6}, {0, 4, 2, 0, 2.2},
                                    {1, 2, 0, 0, 0.7}, {1, 2, 0, 0, 2.5}, {1, 3, 1, 0, 1.3}};
    const PlanData data = make_plan(z, xyz, f);
    const CoreMatrices got = build(data, CoreMatrixOptions{});
    const int n = data.n_orbitals();
    const double R = std::hypot(xyz[3] - xyz[0], xyz[4] - xyz[1], xyz[5] - xyz[2]);
    double v_same = 0.0, v_other = 0.0, dipole = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            const Orbital &a = f[i], &b = f[j];
            const std::size_t at = static_cast<std::size_t>(i) * n + j;
            if (a.center != b.center) {
                const double v = -z[a.center] * attraction_to_own(a, b, xyz) - z[b.center] * attraction_to_own(b, a, xyz);
                v_other = std::max(v_other, std::abs(got.V_ne[at] - v));
                if (a.l == 0) { // (x_k - X_k) r^(n-1) s = a p function / sqrt(3)
                    const std::vector<double>* d[3] = {&got.dipole_x, &got.dipole_y, &got.dipole_z};
                    const int m[3] = {1, -1, 0};
                    for (int k = 0; k < 3; ++k) {
                        const Orbital p{a.center, a.n + 1, 1, m[k], a.alpha};
                        const double moment = radial_norm(a.n, a.alpha) / radial_norm(a.n + 1, a.alpha) / std::sqrt(3.0) * overlap(p, b, xyz);
                        dipole = std::max(dipole, std::abs((*d[k])[at] - moment - xyz[3 * a.center + k] * got.S[at]));
                    }
                }
            } else if (a.l == 0 && b.l == 0) { // both 2s: density N r^2 exp(-p r), potential at 0 and at R
                const double p = a.alpha + b.alpha, N = radial_norm(2, a.alpha) * radial_norm(2, b.alpha), q = p * R, e = std::exp(-q);
                const double at_nucleus = N * 6.0 / std::pow(p, 4);
                const double inside = N * (24.0 - e * (24.0 + q * (24.0 + q * (12.0 + q * (4.0 + q))))) / std::pow(p, 5) / R;
                const double outside = N * e * (6.0 + q * (6.0 + q * (3.0 + q))) / std::pow(p, 4);
                const double v = -z[a.center] * at_nucleus - z[1 - a.center] * (inside + outside);
                v_same = std::max(v_same, std::abs(got.V_ne[at] - v));
            }
        }
    }
    const bool a = report("two atoms, V, functions on one atom", v_same, 1e-10);
    const bool b = report("two atoms, V, functions on both atoms", v_other, 3e-11);
    const bool c = report("two atoms, dipoles", dipole, 5e-12);
    return a && b && c;
}

bool three_atoms(Builder build) {
    const PlanData data = make_plan({8, 1, 1}, {0.0, 0.0, 0.2211, 0.1, 1.4305, -0.8825, 0.0, -1.4305, -0.8825},
                                    {{0, 1, 0, 0, 31.7}, {0, 2, 0, 0, 2.2}, {0, 2, 1, -1, 2.0}, {0, 2, 1, 0, 2.0}, {0, 2, 1, 1, 2.0},
                                     {1, 1, 0, 0, 1.2}, {2, 1, 0, 0, 1.2}});
    const double lower[] = {
        -254.7061281196768,
        -1.2301203310585, -9.8891501683923,
        0.0000008253160, 0.0005833138233, -9.1612263300989,
        0.0002775448146, 0.2312601399164, -0.0004106465993, -9.0890964062500,
        -0.0000125456733, -0.0104571459696, -0.0062091953280, 0.0047902607228, -8.9834830242463,
        -0.8593966469368, -3.9383578685388, -2.3877188769326, 1.9238318940813, -0.1706191410509, -5.7865568831762,
        -0.8622514667488, -3.9477173888977, 2.3954714411521, 1.9297429582763, -0.0037009892368, -1.7110745409522, -5.7920213983293};
    // W: from the same orbitals expanded in 200 to 250 Gaussians each (make_w_reference.py), good to 4e-9.
    const double lower_w[] = {
        -255951.6410861762124,
        572.5102722313064, -15.9282367757820,
        -0.0001680941638, 0.0008570736626, -57.7583638272406,
        -0.0565282462476, 0.3798474381787, -0.0002782779315, -57.6877367462359,
        0.0025552086450, -0.0171795136042, -0.0060854348705, 0.0046947821902, -57.5843242344344,
        0.0660220659601, -1.2630773650202, -4.3853914967494, 3.4338230289729, -0.3088554866086, -8.3326419117736,
        0.0650751339409, -1.2715811774719, 4.4083155737944, 3.4515831629578, -0.0022953270587, 0.1997297901067, -8.3405108135940};
    CoreMatrixOptions options;
    if (!build(data, options).W.empty()) return false; // only on request
    options.x2c = true;
    const CoreMatrices got = build(data, options);
    double worst = 0.0, worst_w = 0.0;
    const double *expected = lower, *expected_w = lower_w;
    for (int i = 0; i < 7; ++i) {
        for (int j = 0; j <= i; ++j) {
            worst = std::max(worst, std::abs(got.V_ne[7 * i + j] - *expected++));
            worst_w = std::max({worst_w, std::abs(got.W[7 * i + j] - *expected_w), std::abs(got.W[7 * j + i] - *expected_w)});
            ++expected_w;
        }
    }
    const bool v = report("three atoms, V", worst, 5e-11), w = report("three atoms, W", worst_w, 3e-8);
    return v && w;
}

// One radon atom with exponents up to 10000. V and W relative to the diagonal, sqrt(M_ii M_jj).
bool heavy_atom(Builder build) {
    const double z = 86.0;
    std::vector<Orbital> f = {{0, 1, 0, 0, 10000.0}, {0, 1, 0, 0, 900.0}, {0, 1, 0, 0, 86.0}, {0, 2, 0, 0, 72.0}, {0, 6, 0, 0, 2.0}, {0, 7, 0, 0, 2.0}};
    for (int m = -1; m <= 1; ++m) f.push_back({0, 2, 1, m, 300.0});
    for (int m = -1; m <= 1; ++m) f.push_back({0, 6, 1, m, 1.2});
    for (int m = -1; m <= 1; ++m) f.push_back({0, 7, 1, m, 1.2});
    for (int m = -2; m <= 2; ++m) f.push_back({0, 3, 2, m, 37.0});
    for (int m = -3; m <= 3; ++m) f.push_back({0, 4, 3, m, 14.0});
    const PlanData data = make_plan({86}, {0.3, -0.2, 0.1}, f);
    CoreMatrixOptions options;
    options.x2c = true;
    const CoreMatrices got = build(data, options);
    const int n = data.n_orbitals();
    std::vector<double> v(static_cast<std::size_t>(n) * n), w(v.size());
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            const Orbital &a = f[i], &b = f[j];
            if (a.l != b.l || a.m != b.m) continue;
            const double p = a.alpha + b.alpha, norm = -z * radial_norm(a.n, a.alpha) * radial_norm(b.n, b.alpha);
            const auto moment = [p](int k) { return std::tgamma(k + 1.0) / std::pow(p, k + 1); }; // int r^k exp(-p r) dr
            const int k = a.n + b.n - 1;
            const std::size_t at = static_cast<std::size_t>(i) * n + j;
            v[at] = norm * moment(k);
            // int r R_a' R_b' + l (l + 1) R_a R_b / r dr
            const double lowest = (a.n - 1) * (b.n - 1) + a.l * (a.l + 1);
            w[at] = norm * (a.alpha * b.alpha * moment(k) - ((a.n - 1) * b.alpha + (b.n - 1) * a.alpha) * moment(k - 1)
                            + (lowest > 0 ? lowest * moment(k - 2) : 0.0));
        }
    }
    double worst_v = 0.0, worst_w = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            const std::size_t at = static_cast<std::size_t>(i) * n + j, ii = static_cast<std::size_t>(i) * (n + 1), jj = static_cast<std::size_t>(j) * (n + 1);
            worst_v = std::max(worst_v, std::abs(got.V_ne[at] - v[at]) / std::sqrt(v[ii] * v[jj]));
            worst_w = std::max(worst_w, std::abs(got.W[at] - w[at]) / std::sqrt(w[ii] * w[jj]));
        }
    }
    const bool a = report("radon atom, V (relative)", worst_v, 1e-12), b = report("radon atom, W (relative)", worst_w, 3e-12);
    return a && b;
}

} // namespace

int main(int argc, char** argv) {
    const std::string_view backend = argc > 1 ? argv[1] : "host";
    Builder build = build_host;
    if (backend == "cuda") {
#ifdef STO_CORE_HAVE_CUDA
        if (!cuda_available()) return 77;
        build = build_core_matrices_cuda;
#else
        return 77;
#endif
    }
    const bool two = two_atoms(build), three = three_atoms(build), heavy = heavy_atom(build);
    return two && three && heavy ? 0 : 1;
}

// gto-eri-gpu against closed forms: H2 (1sA 1sA | 1sB 1sB), one-centre (2pz)^4, the l = 1..3 sum
// rule, and every one-centre (n1 s n2 s | n3 s n4 s) with n up to 5 (n - l up to 4, as the K and
// Ca shells need) at several exponents, from exact finite sums. Also: results do not depend on the
// tiling.

#include "engine.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

    int failures = 0;

    void close(const std::string& what, double got, double want, double tol) {
        const bool ok = std::abs(got - want) <= tol;
        std::printf("%s %-60s got % .15e want % .15e diff % .2e (tol %.0e)\n", ok ? "ok  " : "FAIL", what.c_str(), got, want, got - want, tol);
        if (!ok) ++failures;
    }

    using gto_eri_gpu::Shell;
    gto_eri_gpu::Engine* engine = nullptr;

    double gpu_one(const std::array<Shell, 4>& sh, const std::array<int, 4>& m) {
        const auto r = engine->compute(sh, {});
        if (!r.converged) {
            std::printf("FAIL did not converge\n");
            ++failures;
        }
        const size_t idx = ((static_cast<size_t>(m[0] + sh[0].l) * (2 * sh[1].l + 1) + (m[1] + sh[1].l)) * (2 * sh[2].l + 1) +
                            (m[2] + sh[2].l)) * (2 * sh[3].l + 1) + (m[3] + sh[3].l);
        return r.value[idx];
    }

    Shell shell(int n, int l, double zeta, double x, double y, double z) { return Shell{n, l, zeta, {x, y, z}}; }

    void test_closed_forms() {
        const double R  = 1.4;
        const double h2 = 1 / R - std::exp(-2 * R) * (1 / R + 11.0 / 8 + 3 * R / 4 + R * R / 6);
        const Shell  a = shell(1, 0, 1, 0, 0, 0), b = shell(1, 0, 1, 0, 0, R);
        close("(1sA 1sA | 1sB 1sB) closed form", gpu_one({a, a, b, b}, {0, 0, 0, 0}), h2, 1e-12);
        const Shell s = shell(1, 0, 1.3, 0.2, -0.1, 0.4);
        close("(1s 1s | 1s 1s) one-centre = 5 zeta / 8", gpu_one({s, s, s, s}, {0, 0, 0, 0}), 5 * 1.3 / 8, 1e-12);
        const Shell pz = shell(2, 1, 0.9, 0, 0, 0);
        close("(2pz 2pz | 2pz 2pz) one-centre", gpu_one({pz, pz, pz, pz}, {0, 0, 0, 0}), 0.9 * (93.0 + 4.0 / 25 * 45) / 256, 1e-12);
        // Sum rule over the diagonal of one shell quartet: sum_m (lm lm | 1s_B 1s_B) = (2l+1) (s s | 1s_B 1s_B).
        const Shell B = shell(1, 0, 1.1, 0.7, -1.2, 1.9);
        for (int l = 1; l <= 3; ++l) {
            const Shell f = shell(l + 1, l, 1.4, 0, 0, 0), f0 = shell(l + 1, 0, 1.4, 0, 0, 0);
            const auto  r = engine->compute({f, f, B, B}, {});
            double      sum = 0.0;
            for (int m = 0; m < 2 * l + 1; ++m) sum += r.value[static_cast<size_t>(m * (2 * l + 1) + m)];
            close("sum rule l = " + std::to_string(l), sum, (2 * l + 1) * gpu_one({f0, f0, B, B}, {0, 0, 0, 0}), 1e-11);
        }
    }

    // (n1 s n2 s | n3 s n4 s) on one centre. With rho_A(r) = N1 N2 r^a e^(-alpha r), a = n1 + n2 - 2,
    // alpha = z1 + z2 (and rho_B likewise), the s harmonics leave
    //     I = int int r1^2 r2^2 rho_A(r1) rho_B(r2) / max(r1, r2) dr1 dr2
    //       = F(a + 1, b + 2, alpha, beta) + F(b + 1, a + 2, beta, alpha),
    //     F(p, k, x, y) = int_0^inf r^p e^(-x r) int_0^r t^k e^(-y t) dt dr
    //                   = k! / y^(k+1) sum_{j>k} y^j / j! (p+j)! / (x+y)^(p+j+1),
    // a series of positive terms (the finite form k!/y^(k+1) [p!/x^(p+1) - sum_{j<=k} ...] cancels
    // catastrophically when x >> y). Checked against mpmath quadrature to 1e-29.
    long double fact(int n) {
        long double f = 1;
        for (int i = 2; i <= n; ++i) f *= i;
        return f;
    }
    long double F(int p, int k, long double x, long double y) {
        long double term = fact(p + k + 1) / fact(k + 1) * std::pow(y, k + 1) / std::pow(x + y, p + k + 2);
        long double sum  = 0;
        for (int j = k + 1; j < 100000 && term > sum * 1e-21L; ++j) {
            sum += term;
            term *= y / (j + 1) * (p + j + 1) / (x + y);
        }
        return fact(k) / std::pow(y, k + 1) * sum;
    }
    double one_centre_s(const std::array<int, 4>& n, const std::array<double, 4>& z) {
        long double norm = 1;
        for (size_t i = 0; i < 4; ++i) norm *= std::pow(2.0L * z[i], n[i] + 0.5L) / std::sqrt(fact(2 * n[i]));
        const int         a = n[0] + n[1] - 2, b = n[2] + n[3] - 2;
        const long double alpha = z[0] + z[1], beta = z[2] + z[3];
        return static_cast<double>(norm * (F(a + 1, b + 2, alpha, beta) + F(b + 1, a + 2, beta, alpha)));
    }

    void test_one_centre_s() {
        const std::array<double, 4> exponents{0.45, 1.3, 7.0, 40.0};
        for (int n = 1; n <= 5; ++n) {
            for (double za : exponents) {
                // (ns ns | 1s 1s), (ns ns | ns ns) and a mixed quartet, centre off the origin.
                const std::array<double, 3> c{0.3, -0.7, 1.1};
                const double zb = 1.0 / (1.0 + za) + 0.5;
                const std::array<std::array<int, 4>, 3>    ns{{{n, n, 1, 1}, {n, n, n, n}, {n, std::max(1, n - 1), n, 1}}};
                const std::array<std::array<double, 4>, 3> zs{{{za, za, zb, zb}, {za, za, za, za}, {za, zb, za, zb}}};
                for (size_t q = 0; q < ns.size(); ++q) {
                    std::array<Shell, 4> sh;
                    for (size_t k = 0; k < 4; ++k) sh[k] = Shell{ns[q][k], 0, zs[q][k], c};
                    const double want = one_centre_s(ns[q], zs[q]);
                    char what[120];
                    std::snprintf(what, sizeof what, "one-centre (%ds %ds | %ds %ds) z=%.3g,%.3g,%.3g,%.3g", ns[q][0], ns[q][1],
                                  ns[q][2], ns[q][3], zs[q][0], zs[q][1], zs[q][2], zs[q][3]);
                    close(what, gpu_one(sh, {0, 0, 0, 0}), want, std::max(1e-13, 1e-12 * std::abs(want)));
                }
            }
        }
    }

    // (1sA 1sA | 1sB 1sB) with erf(omega r)/r: in momentum space each density is (1 + k^2/(4 z^2))^-2, so
    //     I = 2/pi int_0^inf (1 + k^2/4za^2)^-2 (1 + k^2/4zb^2)^-2 e^(-k^2/4 omega^2) sin(kR)/(kR) dk.
    // The integrand is even and analytic in k, so the trapezoid rule converges geometrically.
    double long_range_1s(double za, double zb, double R, double omega) {
        const int    n = 4000;
        const double h = 16.0 * omega / n;
        double       sum = 0.5;
        for (int i = 1; i <= n; ++i) {
            const double k = i * h, a = 1 + k * k / (4 * za * za), b = 1 + k * k / (4 * zb * zb);
            sum += std::exp(-k * k / (4 * omega * omega)) / (a * a * b * b) * (R > 0 ? std::sin(k * R) / (k * R) : 1.0);
        }
        return 2.0 / 3.14159265358979323846 * h * sum;
    }

    void test_long_range() {
        for (double omega : {0.2, 0.3, 1.0}) {
            for (double R : {0.0, 1.8}) {
                gto_eri_gpu::Options o;
                o.omega = omega;
                const Shell a = shell(1, 0, 1.3, 0, 0, 0), b = shell(1, 0, 7.66, 0, 0, R);
                const auto  r = engine->compute({a, a, b, b}, o);
                char what[96];
                std::snprintf(what, sizeof what, "erf(%.1f r)/r (1sA 1sA | 1sB 1sB) R = %.1f", omega, R);
                close(what, r.value[0], long_range_1s(1.3, 7.66, R, omega), 1e-12);
            }
        }
    }

    void test_deterministic() {
        const std::array<Shell, 4> sh{shell(4, 3, 1.2, 0, 0, 0), shell(3, 2, 2.0, 2.0, 0, 0), shell(2, 1, 0.8, 0, 2.2, 0.4),
                                      shell(4, 3, 3.0, -1, 1, 1.5)};
        const auto a = engine->level_values(sh, 0.4, {});
        gto_eri_gpu::Options o;
        o.r_bytes = 8192; // different tiling
        const auto b = engine->level_values(sh, 0.4, o);
        bool same = a == b;
        std::printf("%s level values independent of the tiling (%zu components)\n", same ? "ok  " : "FAIL", a.size());
        if (!same) ++failures;
    }

} // namespace

int main() {
    gto_eri_gpu::Engine e(0);
    engine = &e;
    test_closed_forms();
    test_long_range();
    test_deterministic();
    test_one_centre_s();
    std::printf("%s (%d failure%s)\n", failures ? "FAILED" : "PASSED", failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}

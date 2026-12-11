/*
 * The one-centre closed form (one_centre_eri.hpp, doc/one-centre-closed-form.md):
 *
 *  - the specification's ten 50-digit test vectors (section 6);
 *  - every precomputed real Gaunt coefficient against Gauss-Legendre x uniform-phi
 *    quadrature of this test's own real harmonics in the pipeline's convention (exact for
 *    these polynomial integrands -- the specification's convention-proof check, 3.4);
 *  - the 8-fold permutational symmetry;
 *  - build_one_centre_patch against a brute-force scan of every quartet whose four
 *    orbitals share a centre, on a small three-centre basis.
 */

#include "fourier_sto/one_centre_eri.hpp"

#include <cmath>
#include <iostream>
#include <map>
#include <numbers>
#include <string>
#include <string_view>
#include <vector>

namespace {

    using fourier_sto::Sto;

    int failures = 0;

    void expect(bool condition, std::string_view message) {
        if (!condition) {
            std::cerr << "FAILED: " << message << '\n';
            ++failures;
        }
    }

    void expect_close(f64 got, f64 want, f64 rel_tol, const std::string& what) {
        const f64 error = std::abs(got - want) / std::max(std::abs(want), 1e-300);
        if (!(error <= rel_tol)) {
            std::cerr << "FAILED: " << what << ": got " << got << ", want " << want << " (rel " << error << ")\n";
            ++failures;
        }
    }

    /** Condon-Shortley-free associated Legendre P_l^m(x), m >= 0 (P_m^m > 0 near x = 1). */
    f64 legendre(int l, int m, f64 x) {
        f64 pmm = 1.0;
        const f64 s = std::sqrt(std::max(0.0, 1.0 - x * x));
        for (int i = 1; i <= m; ++i) {
            pmm *= (2 * i - 1) * s;
        }
        if (l == m) {
            return pmm;
        }
        f64 pm1 = x * (2 * m + 1) * pmm;
        for (int ll = m + 2; ll <= l; ++ll) {
            const f64 next = ((2 * ll - 1) * x * pm1 - (ll + m - 1) * pmm) / (ll - m);
            pmm = pm1;
            pm1 = next;
        }
        return pm1;
    }

    f64 factorial(int n) {
        f64 out = 1.0;
        for (int i = 2; i <= n; ++i) {
            out *= i;
        }
        return out;
    }

    /** Real orthonormal Y_lm, m > 0 cos, m < 0 sin -- the convention used throughout (docs/conventions.md). */
    f64 real_harmonic(int l, int m, f64 cos_theta, f64 phi) {
        const int am   = std::abs(m);
        const f64 norm = std::sqrt((2 * l + 1) / (4 * std::numbers::pi) * factorial(l - am) / factorial(l + am));
        const f64 p    = legendre(l, am, cos_theta);
        if (m == 0) {
            return norm * p;
        }
        return std::numbers::sqrt2 * norm * p * (m > 0 ? std::cos(am * phi) : std::sin(am * phi));
    }

    /** Gauss-Legendre nodes and weights on [-1, 1] (Newton on P_n). */
    void gauss_legendre(int n, std::vector<f64>& x, std::vector<f64>& w) {
        x.assign(n, 0.0);
        w.assign(n, 0.0);
        for (int i = 0; i < n; ++i) {
            f64 z = std::cos(std::numbers::pi * (i + 0.75) / (n + 0.5));
            for (int iteration = 0; iteration < 100; ++iteration) {
                f64 p0 = 1.0, p1 = z;
                for (int k = 2; k <= n; ++k) {
                    const f64 p2 = ((2 * k - 1) * z * p1 - (k - 1) * p0) / k;
                    p0           = p1;
                    p1           = p2;
                }
                const f64 dp = n * (z * p1 - p0) / (z * z - 1.0);
                const f64 dz = p1 / dp;
                z -= dz;
                if (std::abs(dz) < 1e-16) {
                    f64 q0 = 1.0, q1 = z;
                    for (int k = 2; k <= n; ++k) {
                        const f64 q2 = ((2 * k - 1) * z * q1 - (k - 1) * q0) / k;
                        q0           = q1;
                        q1           = q2;
                    }
                    const f64 dq = n * (z * q1 - q0) / (z * z - 1.0);
                    x[i]         = z;
                    w[i]         = 2.0 / ((1.0 - z * z) * dq * dq);
                    break;
                }
            }
        }
    }

    void test_vectors() {
        struct Case {
            Sto         a, b, c, d;
            f64         want;
            const char* name;
        };
        const Sto s1_244{1, 0, 0, 24.4};
        const Sto s1_348{1, 0, 0, 34.8};
        const Sto s2_1135{2, 0, 0, 11.35};
        const Sto p0_1605{2, 1, 0, 16.05};
        const Sto p1_1605{2, 1, 1, 16.05};
        const Sto pm1_1045{2, 1, -1, 10.45};
        const Sto d1_31{3, 2, 1, 3.1};
        const Sto f0_22{4, 3, 0, 2.2};
        const Sto s3_67{3, 0, 0, 6.7};
        const Sto d0_69{3, 2, 0, 6.9};
        const Case cases[] = {
            {s1_244, s1_244, s1_244, s1_244, 15.25, "(1s1s|1s1s) zeta 24.4 = 5 zeta / 8"},
            {s1_348, s1_348, s1_348, s1_348, 21.75, "(1s1s|1s1s) zeta 34.8"},
            {s1_348, s2_1135, s1_348, s2_1135, 0.78337152001460175, "(1s 2s|1s 2s)"},
            {p0_1605, p0_1605, p0_1605, p0_1605, 6.2820703125000037, "(2p0 2p0|2p0 2p0)"},
            {p1_1605, pm1_1045, p1_1605, pm1_1045, 0.22241676819999240, "(2p1 2p-1|2p1 2p-1)"},
            {d1_31, d1_31, d1_31, d1_31, 0.85719959077380992, "(3d1 3d1|3d1 3d1)"},
            {f0_22, f0_22, f0_22, f0_22, 0.47172106508806794, "(4f0 4f0|4f0 4f0)"},
            {s1_348, s1_348, s1_348, s2_1135, 3.6820213517008855, "(1s1s|1s 2s)"},
            {p0_1605, p0_1605, s1_348, s3_67, 0.17136503097374756, "(2p0 2p0|1s 3s)"},
            {d0_69, d0_69, f0_22, f0_22, 0.55569904846826446, "(3d0 3d0|4f0 4f0)"},
        };
        // The specification's reference column itself carries ~1e-16..2e-15 (Gaunt
        // coefficients from double quadrature); its own double implementation is within 3.1e-15.
        // Measured here: <= 5e-15 with Apple libm, 6.2e-15 for (4f0 4f0|4f0 4f0) with glibc.
        for (const Case& c : cases) {
            expect_close(fourier_sto::one_centre_eri(c.a, c.b, c.c, c.d), c.want, 1e-14, c.name);
        }
    }

    void test_gaunt_table() {
        std::vector<f64> x, w;
        gauss_legendre(16, x, w); // exact to degree 31 in cos(theta); integrands reach 16
        const int n_phi = 40;     // exact for trigonometric degree < 40; integrands reach 16
        f64       worst = 0.0;
        int       nonzero = 0;
        for (int l1 = 0; l1 <= 4; ++l1) {
            for (int m1 = -l1; m1 <= l1; ++m1) {
                for (int l2 = 0; l2 <= 4; ++l2) {
                    for (int m2 = -l2; m2 <= l2; ++m2) {
                        for (int big_l = 0; big_l <= 8; ++big_l) {
                            for (int big_m = -big_l; big_m <= big_l; ++big_m) {
                                f64 quad = 0.0;
                                for (usize i = 0; i < x.size(); ++i) {
                                    for (int j = 0; j < n_phi; ++j) {
                                        const f64 phi = 2 * std::numbers::pi * j / n_phi;
                                        quad += w[i] * (2 * std::numbers::pi / n_phi)
                                                * real_harmonic(l1, m1, x[i], phi) * real_harmonic(l2, m2, x[i], phi)
                                                * real_harmonic(big_l, big_m, x[i], phi);
                                    }
                                }
                                const f64 table = fourier_sto::real_gaunt(l1, m1, l2, m2, big_l, big_m);
                                worst = std::max(worst, std::abs(table - quad));
                                nonzero += table != 0.0;
                            }
                        }
                    }
                }
            }
        }
        std::cout << "Gaunt table: " << nonzero << " nonzero, max |table - quadrature| = " << worst << '\n';
        expect(worst < 1e-14, "precomputed Gaunt coefficients match quadrature of the pipeline's harmonics");
    }

    void test_symmetry() {
        const Sto a{3, 2, -1, 2.9};
        const Sto b{2, 1, 1, 1.7};
        const Sto c{4, 3, -2, 1.1}; // d_yz p_x ~ xyz is pure L = 3, M = -2, as is f(-2) s
        const Sto d{1, 0, 0, 3.3};
        const f64 ref = fourier_sto::one_centre_eri(a, b, c, d);
        expect(ref != 0.0, "symmetry case is not zero by selection rules");
        for (const f64 other : {fourier_sto::one_centre_eri(b, a, c, d), fourier_sto::one_centre_eri(a, b, d, c),
                                fourier_sto::one_centre_eri(c, d, a, b), fourier_sto::one_centre_eri(d, c, b, a)}) {
            expect_close(other, ref, 1e-14, "8-fold permutational symmetry");
        }
        // A pair product with no L in common with the other: (s s | s d) = 0.
        expect(fourier_sto::one_centre_eri({1, 0, 0, 2.0}, {2, 0, 0, 1.0}, {1, 0, 0, 2.0}, {3, 2, 1, 1.0}) == 0.0,
               "(ss|sd) vanishes");
    }

    void test_patch() {
        // Three centres; orbitals deliberately interleaved across centres.
        const std::vector<i32> centre{10, 20, 10, 30, 10, 10, 30, 10, 20};
        const std::vector<i16> n{1, 1, 2, 1, 2, 2, 2, 3, 2};
        const std::vector<i16> l{0, 0, 0, 0, 1, 1, 1, 2, 0};
        const std::vector<i16> m{0, 0, 0, 0, -1, 1, 0, 2, 0};
        const std::vector<f64> zeta{7.66, 1.24, 2.25, 1.3, 2.25, 2.25, 1.9, 1.1, 0.8};
        const usize nb = centre.size();
        const usize np = nb * (nb + 1) / 2;
        std::vector<i32> lut(nb * nb, -1);
        i32              next = 0;
        for (usize nu = 0; nu < nb; ++nu) {
            for (usize mu = 0; mu <= nu; ++mu) {
                lut[mu * nb + nu] = lut[nu * nb + mu] = next++;
            }
        }
        const auto patch = fourier_sto::build_one_centre_patch(centre, n, l, m, zeta, lut, np, 3);

        std::map<u64, f64> brute;
        const auto sto = [&](usize i) { return Sto{n[i], l[i], m[i], zeta[i]}; };
        for (usize a = 0; a < nb; ++a) {
            for (usize b = a; b < nb; ++b) {
                for (usize c = 0; c < nb; ++c) {
                    for (usize d = c; d < nb; ++d) {
                        if (centre[a] != centre[b] || centre[a] != centre[c] || centre[a] != centre[d]) {
                            continue;
                        }
                        u64 p = static_cast<u64>(lut[a * nb + b]);
                        u64 q = static_cast<u64>(lut[c * nb + d]);
                        if (p > q) {
                            continue;
                        }
                        brute[p * (2 * np - p + 1) / 2 + (q - p)] =
                            fourier_sto::one_centre_eri(sto(a), sto(b), sto(c), sto(d));
                    }
                }
            }
        }
        expect(patch.slots.size() == brute.size(), "patch has every one-centre slot and nothing else");
        usize i = 0;
        for (const auto& [slot, value] : brute) {
            if (i >= patch.slots.size()) {
                break;
            }
            expect(patch.slots[i] == slot, "patch slots ascending and equal to the brute-force set");
            expect(patch.values[i] == value, "patch value equals one_centre_eri");
            ++i;
        }
        // Centre 10 has 5 orbitals (15 pairs, 120 quartets), 20 and 30 have 2 (3 pairs, 6 each).
        expect(brute.size() == 120 + 6 + 6, "expected one-centre count");
    }

} // namespace

int main() {
    try {
        test_vectors();
        test_gaunt_table();
        test_symmetry();
        test_patch();
    } catch (const std::exception& error) {
        std::cerr << "unexpected exception: " << error.what() << '\n';
        return 1;
    }
    if (failures == 0) {
        std::cout << "one-centre closed form: all checks passed\n";
    }
    return failures == 0 ? 0 : 1;
}

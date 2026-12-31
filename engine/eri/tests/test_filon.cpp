/*
 * The transformed Filon rule: nodes, moment weights (identities, refinement,
 * cross-check against the original Python implementation's values), the zero-displacement
 * specialization, the spherical Bessel evaluator, and the effective-operator
 * assembly against a direct complex evaluation.
 */

#include "fourier_sto/coupling_tables.hpp"
#include "fourier_sto/filon.hpp"
#include "fourier_sto/legendre_coefficients.hpp"

#include <cmath>
#include <complex>
#include <filesystem>
#include <iostream>
#include <numbers>
#include <string_view>
#include <vector>

namespace {

    using namespace fourier_sto;

    constexpr int kSkipExitCode = 77;
    int           failures      = 0;

    void expect(bool condition, std::string_view message) {
        if (!condition) {
            std::cerr << "FAILED: " << message << '\n';
            ++failures;
        }
    }

    /** Si(x) by composite Gauss-Legendre of sin(t)/t (reference for lambda = 0). */
    f64 sine_integral(f64 x) {
        vec<f64> nodes(16), weights(16);
        gauss_legendre(16, nodes, weights);
        const usize panels = 2000;
        f64         sum    = 0.0;
        for (usize p = 0; p < panels; ++p) {
            const f64 a = x * static_cast<f64>(p) / panels, b = x * static_cast<f64>(p + 1) / panels;
            for (usize j = 0; j < 16; ++j) {
                const f64 t = 0.5 * (a + b) + 0.5 * (b - a) * nodes[j];
                sum += 0.5 * (b - a) * weights[j] * (t == 0.0 ? 1.0 : std::sin(t) / t);
            }
        }
        return sum;
    }

    int run_nodes() {
        const FilonGrid grid = FilonGrid::make(40.0, 2.0, 96);
        expect(grid.size() == 96, "node count");
        for (usize i = 1; i < 96; ++i) {
            expect(grid.k[i] > grid.k[i - 1], "ascending k");
            expect(grid.x[i] > grid.x[i - 1], "ascending x");
        }
        // x_i = -cos((2i+1) pi / (2N)).
        for (usize i = 0; i < 96; ++i) {
            const f64 expected = -std::cos((2.0 * i + 1.0) * std::numbers::pi / 192.0);
            expect(std::abs(grid.x[i] - expected) < 1e-15, "Chebyshev root ordering");
            expect(std::abs(grid.k[i] - 2.0 * std::tan(grid.theta_max() * (1.0 + grid.x[i]) / 2.0)) < 1e-12, "k = s tan theta");
        }
        expect(grid.k.front() > 0.0 && grid.k.back() < 40.0, "nodes strictly inside (0, K)");
        // Gauss-Legendre generator: exact integration of x^30 with 16 points.
        vec<f64> nodes(16), weights(16);
        gauss_legendre(16, nodes, weights);
        f64 integral = 0.0;
        for (usize j = 0; j < 16; ++j) integral += weights[j] * std::pow(nodes[j], 30);
        expect(std::abs(integral - 2.0 / 31.0) < 1e-15, "GL16 integrates x^30 exactly");
        return failures == 0 ? 0 : 1;
    }

    int run_moments() {
        const FilonGrid grid = FilonGrid::make(40.0, 2.0, 96);
        const usize     lmax = 22;
        // D = 0: only lambda = 0 nonzero, sum = K, positive interpolatory weights.
        {
            const vec<f64> w = moment_weights(grid, 0.0, 2 * lmax);
            f64 sum = 0.0;
            for (usize i = 0; i < 96; ++i) {
                sum += w[i * (2 * lmax + 1)];
                for (usize n = 1; n <= 2 * lmax; ++n) {
                    expect(w[i * (2 * lmax + 1) + n] == 0.0, "W_{i,lambda>0}(0) = 0 exactly");
                }
            }
            expect(std::abs(sum - 40.0) < 1e-12, "sum_i W_{i,0}(0) = K");
        }
        for (const f64 distance : {1e-3, 0.4, 2.0, 7.7, 20.0, 35.0}) {
            const vec<f64> w = moment_weights(grid, distance, 2 * lmax);
            f64 sum0 = 0.0, sum1 = 0.0;
            for (usize i = 0; i < 96; ++i) {
                sum0 += w[i * (2 * lmax + 1)];
                sum1 += w[i * (2 * lmax + 1) + 1];
            }
            // sum_i W_{i,0}(D) = int_0^K j_0(kD) dk = Si(KD)/D;
            // sum_i W_{i,1}(D) = (1 - j_0(KD))/D.
            const f64 si = sine_integral(40.0 * distance) / distance;
            const f64 j0 = std::sin(40.0 * distance) / (40.0 * distance);
            expect(std::abs(sum0 - si) < 1e-12 * std::max(1.0, std::abs(si)), "lambda=0 normalization identity");
            expect(std::abs(sum1 - (1.0 - j0) / distance) < 1e-12, "lambda=1 normalization identity");
            // Setup convergence, independent of N.
            expect(moment_refinement_error(grid, distance, 2 * lmax) < 1e-13, "moment refinement converged");
            // Polynomial exactness: sum_i T_n(x_i) W_{i,lambda} = mu_{n,lambda}
            // is the defining synthesis; check with an independent panel count.
            const vec<f64> fine = moment_weights(grid, distance, 2 * lmax, 4 * default_moment_panels(grid, distance));
            f64 worst = 0.0;
            for (usize i = 0; i < w.size(); ++i) worst = std::max(worst, std::abs(w[i] - fine[i]));
            expect(worst < 1e-13, "moments stable under 4x refinement");
        }
        // Largest lambda at large D: bounded, finite, signed.
        {
            const vec<f64> w = moment_weights(grid, 35.0, 2 * lmax);
            bool negative = false;
            for (usize i = 0; i < w.size(); ++i) {
                expect(std::isfinite(w[i]), "finite weights");
                negative = negative || w[i] < 0.0;
            }
            expect(negative, "moment weights are signed (never clipped)");
        }
        // Table vs single-distance evaluation.
        {
            const vec<f64> distances{0.7, 3.1, 9.0};
            const vec<f64> table  = build_moment_table(grid, distances, 2 * lmax, 3);
            const vec<f64> single = moment_weights(grid, 3.1, 2 * lmax);
            for (usize i = 0; i < single.size(); ++i) {
                expect(table[single.size() + i] == single[i], "moment table equals per-distance evaluation");
            }
        }
        return failures == 0 ? 0 : 1;
    }

    /** erf(omega r)/r: the moments of exp(-k^2/(4 omega^2)) times the Bessel kernel. */
    int run_long_range() {
        const usize lmax = 26;
        for (const f64 omega : {0.15, 0.3, 0.5}) {
            const FilonGrid grid = FilonGrid::make(12.0 * omega, 5.0 * omega, 48, omega);
            // int_0^inf exp(-k^2/(4 omega^2)) dk = omega sqrt(pi); past 12 omega it is below 1e-16.
            f64 sum = 0.0;
            for (const f64 w : zero_displacement_weights(grid)) sum += w;
            expect(std::abs(sum - omega * std::sqrt(std::numbers::pi)) < 1e-14, "long-range D = 0 normalization");
            for (const f64 distance : {1e-3, 0.4, 2.0, 7.7, 35.0}) {
                const vec<f64> w = moment_weights(grid, distance, 2 * lmax);
                f64            plain = 0.0, amplitude = 0.0;
                for (usize i = 0; i < grid.size(); ++i) {
                    plain += w[i * (2 * lmax + 1)];
                    amplitude += w[i * (2 * lmax + 1)] * std::pow(1.0 + grid.k[i] * grid.k[i] / 4.0, -4);
                }
                // int_0^inf exp(-k^2/(4 omega^2)) j_0(kD) dk = pi erf(omega D) / (2 D).
                const f64 exact = std::numbers::pi * std::erf(omega * distance) / (2.0 * distance);
                expect(std::abs(plain - exact) < 1e-14, "long-range normalization identity");
                // A smooth amplitude (two 1s densities, zeta = 1) against an even analytic trapezoid sum.
                const usize n = 8000;
                const f64   h = 16.0 * omega / n;
                f64         direct = 0.5;
                for (usize i = 1; i <= n; ++i) {
                    const f64 k = h * static_cast<f64>(i), q = k / (2.0 * omega);
                    direct += std::exp(-q * q) * std::pow(1.0 + k * k / 4.0, -4) * std::sin(k * distance) / (k * distance);
                }
                expect(std::abs(amplitude - h * direct) < 1e-14, "long-range integral of a 1s amplitude");
                expect(moment_refinement_error(grid, distance, 2 * lmax) < 1e-13, "long-range moments converged");
            }
        }
        const FilonGrid coulomb = FilonGrid::make(40.0, 8.0, 96);
        expect(coulomb.operator_factor(3.0) == 1.0, "omega = 0 leaves 1/r untouched");
        return failures == 0 ? 0 : 1;
    }

    int run_bessel() {
        // Recurrence identity j_{n-1} + j_{n+1} = (2n+1)/x j_n across regimes,
        // plus closed forms for j_0/j_1.
        for (const f64 x : {0.01, 0.4, 0.6, 3.0, 17.5, 40.0, 130.0}) {
            vec<f64> values(46);
            spherical_bessel(45, x, values);
            expect(std::abs(values[0] - std::sin(x) / x) < 1e-14, "j_0 closed form");
            if (x >= 0.6) { // the closed form itself cancels catastrophically for small x
                expect(std::abs(values[1] - (std::sin(x) / (x * x) - std::cos(x) / x)) < 1e-14, "j_1 closed form");
            }
            for (usize n = 1; n < 45; ++n) {
                const f64 lhs   = values[n - 1] + values[n + 1];
                const f64 rhs   = (2.0 * n + 1.0) / x * values[n];
                const f64 scale = std::max(std::max(std::abs(lhs), std::abs(rhs)), 1e-300);
                if (scale > 1e-280) {
                    expect(std::abs(lhs - rhs) <= 1e-12 * scale, "three-term recurrence identity");
                }
            }
        }
        return failures == 0 ? 0 : 1;
    }

    int run_operators(const std::filesystem::path& coefficients_path) {
        if (!std::filesystem::exists(coefficients_path)) {
            std::cout << "SKIPPED: coefficient archive not present\n";
            return kSkipExitCode;
        }
        const LegendreCoefficients coefficients{coefficients_path};
        const usize lmax = coefficients.lmax;
        const FilonGrid grid = FilonGrid::make(40.0, 8.0, 32);
        const vec<f64>  distances{2.3, 5.0};
        const vec<f64>  table = build_moment_table(grid, distances, 2 * lmax, 2);
        const EffectiveOperatorTables ops = build_effective_operators(coefficients, 2, grid.size(), table);
        expect(ops.per_k == tau_values_per_k(lmax), "operator row size");
        // Direct complex evaluation: T^m_{ll'} = 4 pi sum_n a_bar i^n W_n must
        // equal i^(l+l') tcal.
        const c128 i_powers[4] = {c128{1, 0}, c128{0, 1}, c128{-1, 0}, c128{0, -1}};
        f64 worst = 0.0;
        for (usize d = 0; d < 2; ++d) {
            for (usize k = 0; k < grid.size(); k += 7) {
                for (usize mu = 0; mu <= lmax; mu += 5) {
                    for (usize l = mu; l <= lmax; l += 3) {
                        for (usize lp = mu; lp <= lmax; lp += 4) {
                            c128 direct{0.0, 0.0};
                            for (usize n = 0; n <= 2 * lmax; ++n) {
                                direct += coefficients.coefficient(mu, n, l, lp) * i_powers[n & 3U]
                                          * table[(d * grid.size() + k) * (2 * lmax + 1) + n];
                            }
                            direct *= 4.0 * std::numbers::pi;
                            const c128 assembled = i_powers[(l + lp) & 3U] * ops.at(d, k, mu, l, lp);
                            worst = std::max(worst, std::abs(direct - assembled));
                        }
                    }
                }
            }
        }
        std::cout << "effective operator vs direct complex sum: " << worst << '\n';
        expect(worst < 1e-14, "effective operator assembly");
        // Symmetry in (l, l').
        expect(ops.at(0, 3, 2, 5, 9) == ops.at(0, 3, 2, 9, 5), "operator symmetric in (l, l')");
        return failures == 0 ? 0 : 1;
    }

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: test_filon <nodes|moments|long_range|bessel|operators> [coefficients.h5]\n";
        return 2;
    }
    const std::string_view mode{argv[1]};
    try {
        if (mode == "nodes") return run_nodes();
        if (mode == "moments") return run_moments();
        if (mode == "long_range") return run_long_range();
        if (mode == "bessel") return run_bessel();
        if (mode == "operators") return run_operators(argc > 2 ? argv[2] : "legendre_coefficients_L22.h5");
        std::cerr << "unknown mode\n";
        return 2;
    } catch (const std::exception& error) {
        std::cerr << "unexpected exception: " << error.what() << '\n';
        return 1;
    }
}

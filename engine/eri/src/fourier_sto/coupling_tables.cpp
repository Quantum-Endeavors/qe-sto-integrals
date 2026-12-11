#include "fourier_sto/coupling_tables.hpp"

#include "fourier_sto/legendre_coefficients.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace fourier_sto {

    namespace {

        constexpr f64   kSeriesThreshold = 0.5;
        constexpr usize kForwardMargin   = 12;
        constexpr usize kDownwardMargin  = 64;
        constexpr f64   kRescaleLimit    = 1e250;

        void bessel_series(usize n_max, f64 x, span<f64> out) {
            const f64 half_x_squared = 0.5 * x * x;
            for (usize n = 0; n <= n_max; ++n) {
                f64 term = 1.0;
                for (usize factor = 1; factor <= n; ++factor) {
                    term *= x / static_cast<f64>(2 * factor + 1);
                }
                f64 sum = term;
                for (usize t = 1; t <= 24; ++t) {
                    term *= -half_x_squared / (static_cast<f64>(t) * static_cast<f64>(2 * (n + t) + 1));
                    sum += term;
                    if (std::abs(term) <= std::abs(sum) * 1e-18) {
                        break;
                    }
                }
                out[n] = sum;
            }
        }

        void bessel_forward(usize n_max, f64 x, span<f64> out) {
            const f64 sin_x = std::sin(x);
            const f64 cos_x = std::cos(x);
            out[0]          = sin_x / x;
            if (n_max == 0) {
                return;
            }
            out[1] = sin_x / (x * x) - cos_x / x;
            for (usize n = 1; n + 1 <= n_max; ++n) {
                out[n + 1] = static_cast<f64>(2 * n + 1) / x * out[n] - out[n - 1];
            }
        }

        void bessel_downward(usize n_max, f64 x, span<f64> out) {
            const usize start = n_max + kDownwardMargin;
            f64         above = 0.0;
            f64         here  = 1e-30;
            for (usize n = start; n-- > 0;) {
                const f64 below = static_cast<f64>(2 * n + 3) / x * here - above;
                above           = here;
                here            = below;
                if (n + 1 <= n_max) {
                    out[n + 1] = above;
                }
                if (std::abs(here) > kRescaleLimit) {
                    here *= 1.0 / kRescaleLimit;
                    above *= 1.0 / kRescaleLimit;
                    for (usize stored = n + 1; stored <= n_max; ++stored) {
                        out[stored] *= 1.0 / kRescaleLimit;
                    }
                }
            }
            out[0] = here;
            const f64 sin_x   = std::sin(x);
            const f64 cos_x   = std::cos(x);
            const f64 exact_0 = sin_x / x;
            const f64 exact_1 = sin_x / (x * x) - cos_x / x;
            const f64 scale   = std::abs(exact_0) >= std::abs(exact_1) ? exact_0 / out[0] : exact_1 / out[1];
            for (usize n = 0; n <= n_max; ++n) {
                out[n] *= scale;
            }
        }

    } // namespace

    void spherical_bessel(usize n_max, f64 x, span<f64> out) {
        if (out.size() != n_max + 1) {
            throw std::invalid_argument("spherical_bessel output span has the wrong size");
        }
        if (!(x >= 0.0)) {
            throw std::invalid_argument("spherical_bessel requires x >= 0");
        }
        if (x == 0.0) {
            std::ranges::fill(out, 0.0);
            out[0] = 1.0;
            return;
        }
        if (x < kSeriesThreshold) {
            bessel_series(n_max, x, out);
        } else if (x > static_cast<f64>(n_max + kForwardMargin)) {
            bessel_forward(n_max, x, out);
        } else if (n_max == 0) {
            out[0] = std::sin(x) / x;
        } else {
            bessel_downward(n_max, x, out);
        }
    }

    EffectiveOperatorTables build_effective_operators(const LegendreCoefficients& coefficients,
                                                      usize n_distances, usize n_k,
                                                      span<const f64> moment_table) {
        EffectiveOperatorTables tables;
        tables.lmax        = coefficients.lmax;
        tables.n_k         = n_k;
        tables.n_distances = n_distances;
        tables.per_k       = tau_values_per_k(tables.lmax);
        const usize n_orders = coefficients.nmax + 1; // 2 lmax + 1
        if (moment_table.size() != n_distances * n_k * n_orders) {
            throw std::invalid_argument("moment table has the wrong size for the operator assembly");
        }

        tables.mu_offsets.reserve(tables.lmax + 2);
        i32 offset = 0;
        for (usize mu = 0; mu <= tables.lmax + 1; ++mu) {
            tables.mu_offsets.push_back(offset);
            if (mu <= tables.lmax) {
                const auto dimension = static_cast<i32>(tables.lmax - mu + 1);
                offset += dimension * dimension;
            }
        }
        tables.values.assign(n_distances * n_k * tables.per_k, 0.0);
        constexpr f64 four_pi = 4.0 * std::numbers::pi;

        for (usize d = 0; d < n_distances; ++d) {
            for (usize k = 0; k < n_k; ++k) {
                const span<const f64> weights = moment_table.subspan((d * n_k + k) * n_orders, n_orders);
                const auto row = span<f64>(tables.values).subspan((d * n_k + k) * tables.per_k, tables.per_k);
                for (usize mu = 0; mu <= tables.lmax; ++mu) {
                    const usize dimension = tables.lmax - mu + 1;
                    const auto  block     = coefficients.block_view(mu);
                    const auto  base      = static_cast<usize>(tables.mu_offsets[mu]);
                    for (usize l_local = 0; l_local < dimension; ++l_local) {
                        for (usize lp_local = 0; lp_local <= l_local; ++lp_local) {
                            const usize l  = mu + l_local;
                            const usize lp = mu + lp_local;
                            f64         sum = 0.0;
                            for (usize n = l - lp; n <= l + lp; n += 2) {
                                const f64 value = block[n, l_local, lp_local];
                                const f64 sign  = (((l + lp - n) / 2) % 2 == 0) ? 1.0 : -1.0;
                                sum += value * sign * weights[n];
                            }
                            const f64 tcal                             = four_pi * sum;
                            row[base + l_local * dimension + lp_local] = tcal;
                            row[base + lp_local * dimension + l_local] = tcal;
                        }
                    }
                }
            }
        }
        return tables;
    }

    CoefficientInputs extract_coefficient_inputs(const LegendreCoefficients& coefficients) {
        CoefficientInputs inputs;
        inputs.values = coefficients.values;
        inputs.lmax   = coefficients.lmax;
        inputs.nmax   = coefficients.nmax;
        inputs.mu_offsets.reserve(coefficients.mu_offsets.size());
        for (const i64 offset : coefficients.mu_offsets) {
            if (offset < 0 || offset > std::numeric_limits<i32>::max()) {
                throw std::runtime_error("coefficient mu offset does not fit an i32");
            }
            inputs.mu_offsets.push_back(static_cast<i32>(offset));
        }
        return inputs;
    }

} // namespace fourier_sto

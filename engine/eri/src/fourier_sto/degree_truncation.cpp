#include "fourier_sto/degree_truncation.hpp"

#include "fourier_sto/contraction_plan.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <utility>

namespace fourier_sto {

    vec<f64> node_operator_norms(const FilonGrid& grid, usize n_tail) {
        // L_i(x) = T_N(x) / (T_N'(x_i) (x - x_i)) with x = cos(phi), T_N(x) = cos(N phi). A midpoint sum
        // is accurate to well under a percent, and the bound has far more slack than that.
        constexpr usize kPoints = 20000;
        const usize     n       = grid.n_nodes;
        const f64       step    = std::numbers::pi / static_cast<f64>(kPoints);
        const f64       theta_k = grid.theta_max();
        vec<f64>        norms(n, 0.0);
        vec<f64>        slope(n); // 1 / T_N'(x_i)
        for (usize i = 0; i < n; ++i) {
            const f64 phi = grid.phi(i);
            slope[i]      = std::sin(phi) / (static_cast<f64>(n) * std::sin(static_cast<f64>(n) * phi));
        }
        for (usize p = 0; p < kPoints; ++p) {
            const f64 phi      = (static_cast<f64>(p) + 0.5) * step;
            const f64 x        = std::cos(phi);
            const f64 theta    = 0.5 * theta_k * (1.0 + x);
            const f64 k        = grid.scale * std::tan(theta);
            const f64 jacobian = grid.scale / (std::cos(theta) * std::cos(theta)) * 0.5 * theta_k * std::sin(phi);
            const f64 weight   = step * jacobian * grid.operator_factor(k);
            const f64 value    = std::cos(static_cast<f64>(n) * phi);
            for (usize i = 0; i < n; ++i) {
                const f64 distance = x - grid.x[i];
                norms[i] += weight * (std::abs(distance) < 1e-12 ? 1.0 : std::abs(value * slope[i] / distance));
            }
        }
        norms.resize(n + n_tail, std::numeric_limits<f64>::infinity());
        return norms;
    }

    vec<usize> class_bounds(usize count) {
        const usize classes = std::clamp<usize>(count / kMinClassSize, 1, kMaxClasses);
        vec<usize>  bounds;
        for (usize c = 0; c <= classes; ++c) {
            bounds.push_back(count * c / classes);
        }
        return bounds;
    }

    namespace {

        /** Number of leading degrees whose removal bound exceeds `allowance` (tails never increase with L). */
        [[nodiscard]] usize degrees_needed(std::span<const f64> tail, f64 factor, f64 allowance) {
            if (!std::isfinite(factor)) {
                return tail.size();
            }
            const auto end = std::partition_point(tail.begin(), tail.end(),
                                                  [&](f64 value) { return factor * value > allowance; });
            return static_cast<usize>(end - tail.begin());
        }

    } // namespace

    f64 gemm_cost_us(usize bra_count, usize ket_count, f64 rows) {
        const f64 work = 2.0 * (static_cast<f64>(bra_count) + kGemmHalfCount)
                         * (static_cast<f64>(ket_count) + kGemmHalfCount) * (rows + kGemmHalfRows);
        return kGemmOverheadUs + work / kGemmFlopsPerUs;
    }

    vec<GemmBlock> plan_gemm_blocks(const DegreeClasses& bra, const DegreeClasses& ket, const ClassTails& tails,
                                    std::span<const f64> operator_norms, usize k_begin, usize k_end,
                                    f64 tolerance) {
        const f64 allowance = tolerance / (kTruncationShares * static_cast<f64>(operator_norms.size()));

        vec<usize> needs(bra.size() * ket.size(), 0); // degrees per pair of classes
        for (usize b = 0; b < bra.size(); ++b) {
            for (usize c = 0; c < ket.size(); ++c) {
                usize& need = needs[b * ket.size() + c];
                for (usize k = k_begin; k < k_end; ++k) {
                    const auto tail   = tails.at(bra.first_id + b, k);
                    const f64  factor = kContractionOutsideFactor * operator_norms[k]
                                       * tails.at(ket.first_id + c, k)[0];
                    need = std::max(need, degrees_needed(tail, factor, allowance));
                }
            }
        }

        // The cheapest cut into slabs of neighbouring bra classes, each cut into strips of neighbouring
        // ket classes: two nested shortest-path problems over the class bounds. A block's cost counts
        // rows as degrees^2 per node (m >= 0, real and imaginary).
        const f64  nodes = static_cast<f64>(k_end - k_begin);
        const auto cost  = [nodes](usize bra_count, usize ket_count, usize need) {
            return need > 0 ? gemm_cost_us(bra_count, ket_count, nodes * static_cast<f64>(need * (need + 1))) : 0.0;
        };
        struct Cut {
            f64   cost = 0.0;
            usize from = 0; // the previous bound
            usize need = 0; // degrees of the piece that ends here
        };
        constexpr f64 kUnreached = std::numeric_limits<f64>::infinity();
        struct Slab {
            f64      cost = 0.0;
            usize    from = 0;
            vec<Cut> strips; // [ket.size() + 1]
        };
        vec<Slab> slabs(bra.size() + 1);
        vec<usize> slab_needs(ket.size());
        vec<Cut>  strips(ket.size() + 1);
        for (usize last = 1; last <= bra.size(); ++last) {
            slabs[last].cost = kUnreached;
            std::ranges::fill(slab_needs, usize{0});
            for (usize first = last; first-- > 0;) {
                const usize bra_count = bra.bounds[last] - bra.bounds[first];
                for (usize c = 0; c < ket.size(); ++c) {
                    slab_needs[c] = std::max(slab_needs[c], needs[first * ket.size() + c]);
                }
                for (usize to = 1; to <= ket.size(); ++to) {
                    strips[to].cost = kUnreached;
                    usize need      = 0;
                    for (usize from = to; from-- > 0;) {
                        need            = std::max(need, slab_needs[from]);
                        const f64 total = strips[from].cost
                                          + cost(bra_count, ket.bounds[to] - ket.bounds[from], need);
                        if (total < strips[to].cost) {
                            strips[to] = {total, from, need};
                        }
                    }
                }
                if (const f64 total = slabs[first].cost + strips.back().cost; total < slabs[last].cost) {
                    slabs[last] = {total, first, strips};
                }
            }
        }

        vec<GemmBlock> blocks;
        for (usize last = bra.size(); last > 0; last = slabs[last].from) {
            const Slab& slab      = slabs[last];
            const usize bra_begin = bra.bounds[slab.from];
            const usize bra_count = bra.bounds[last] - bra_begin;
            for (usize to = ket.size(); to > 0; to = slab.strips[to].from) {
                const Cut&  cut       = slab.strips[to];
                const usize ket_begin = ket.bounds[cut.from];
                const usize ket_count = ket.bounds[to] - ket_begin;
                if (cut.need > 0) {
                    blocks.push_back({bra_begin, bra_count, ket_begin, ket_count, cut.need});
                }
            }
        }
        return blocks;
    }

} // namespace fourier_sto

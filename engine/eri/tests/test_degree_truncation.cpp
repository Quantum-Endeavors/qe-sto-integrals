/*
 * The degree truncation's host part: the operator-norm bound against actual moment weights, the
 * class cuts, and the planned GEMM blocks against the per-node requirement they come from.
 */

#include "fourier_sto/contraction_plan.hpp"
#include "fourier_sto/degree_truncation.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <string_view>

namespace {

    using namespace fourier_sto;

    int failures = 0;

    void expect(bool condition, std::string_view message) {
        if (!condition) {
            std::cerr << "FAILED: " << message << '\n';
            ++failures;
        }
    }

    /** |j_lambda| <= 1, so every moment weight is at most int |L_k|; and int |L_k| >= |int L_k|. */
    void operator_norms() {
        for (const f64 omega : {0.0, 0.3}) {
            const FilonGrid grid  = omega > 0.0 ? FilonGrid::make(3.6, 1.5, 48, omega) : FilonGrid::make(40.0, 8.0, 96);
            const vec<f64>  norms = node_operator_norms(grid, 2);
            expect(norms.size() == grid.size() + 2, "one norm per node");
            expect(std::isinf(norms[grid.size()]) && std::isinf(norms[grid.size() + 1]), "tail nodes are not truncated");
            f64 sum = 0.0;
            for (const f64 distance : {0.0, 1.8, 20.0}) {
                const vec<f64> weights = moment_weights(grid, distance, 12);
                for (usize k = 0; k < grid.size(); ++k) {
                    for (usize l = 0; l <= 12; ++l) {
                        expect(std::abs(weights[k * 13 + l]) <= norms[k] * 1.001 + 1e-15, "weights within the norm");
                    }
                }
            }
            for (usize k = 0; k < grid.size(); ++k) {
                sum += norms[k];
            }
            // sum_k int |L_k| is at most the Lebesgue constant (~2/pi log N + 1) times the band.
            expect(sum > grid.k_max * (omega > 0.0 ? 0.1 : 1.0) && sum < 5.0 * grid.k_max, "size of the norms");
        }
    }

    void bounds() {
        expect(class_bounds(0) == vec<usize>({0, 0}), "empty centre");
        expect(class_bounds(100) == vec<usize>({0, 100}), "small centre in one class");
        const vec<usize> many = class_bounds(100000);
        expect(many.size() == kMaxClasses + 1 && many.back() == 100000 && std::ranges::is_sorted(many), "large centre");
    }

    void blocks() {
        constexpr usize n_k = 16, n_degrees = 20;
        const DegreeClasses bra{.bounds = {0, 200, 400, 650}, .first_id = 0};
        const DegreeClasses ket{.bounds = {0, 300, 500}, .first_id = 3};
        ClassTails          tails{.values = vec<f64>(5 * n_k * n_degrees), .n_k = n_k, .n_degrees = n_degrees};
        for (usize c = 0; c < 5; ++c) {
            for (usize k = 0; k < n_k; ++k) {
                for (usize l = 0; l < n_degrees; ++l) {
                    // Classes 0 and 1 are alike; the others decay faster.
                    const f64 rate = c <= 1 ? 1.0 : 1.5 + static_cast<f64>(c);
                    tails.values[(c * n_k + k) * n_degrees + l] =
                        std::exp(-rate * static_cast<f64>(l)) * std::exp(-0.3 * static_cast<f64>(k));
                }
            }
        }
        vec<f64> norms(n_k, 0.7);
        for (const f64 tolerance : {1e-6, 1e-14, 0.0}) {
            for (usize k_begin = 0; k_begin < n_k; k_begin += 8) {
                const vec<GemmBlock> plan = plan_gemm_blocks(bra, ket, tails, norms, k_begin, k_begin + 8, tolerance);
                // Every pair of components is in one block, whose degrees satisfy the bound at every node.
                for (const usize a : {0, 199, 200, 399, 400, 649}) {
                    for (const usize b : {0, 299, 300, 499}) {
                        const usize bra_class = a < 200 ? 0 : (a < 400 ? 1 : 2);
                        const usize ket_class = b < 300 ? 3 : 4;
                        usize covering = 0, degrees = 0;
                        for (const GemmBlock& block : plan) {
                            if (a >= block.bra_begin && a < block.bra_begin + block.bra_count && b >= block.ket_begin
                                && b < block.ket_begin + block.ket_count) {
                                ++covering;
                                degrees = block.degrees;
                            }
                        }
                        expect(covering <= 1, "no pair of components twice");
                        for (usize k = k_begin; k < k_begin + 8 && degrees < n_degrees; ++k) {
                            const f64 factor = 8.0 * norms[k] * tails.at(ket_class, k)[0];
                            expect(factor * tails.at(bra_class, k)[degrees] * kTruncationShares <= tolerance / n_k * 1.0001,
                                   "truncation bound");
                        }
                        if (tolerance == 0.0) {
                            expect(degrees == n_degrees, "zero tolerance keeps everything");
                        }
                    }
                }
                if (tolerance == 0.0) {
                    expect(plan.size() == 1, "equal needs share one GEMM");
                }
            }
        }
        norms.back() = std::numeric_limits<f64>::infinity();
        const vec<GemmBlock> tail_block = plan_gemm_blocks(bra, ket, tails, norms, 8, 16, 1e-6);
        expect(tail_block.size() == 1 && tail_block[0].degrees == n_degrees, "a node without a bound keeps every degree");
    }

    /** The planned cut is no more expensive than one GEMM for everything or one per pair of classes. */
    void cheapest_cut() {
        constexpr usize n_k = 8, n_degrees = 35;
        std::mt19937_64                    random(11);
        std::uniform_real_distribution<f64> rate(0.1, 6.0), scale(-12.0, 0.0);
        for (int trial = 0; trial < 20; ++trial) {
            const usize   size = trial % 2 == 0 ? 40 : 900;
            DegreeClasses bra{.bounds = {0}, .first_id = 0}, ket{.bounds = {0}, .first_id = 5};
            for (usize c = 1; c <= 5; ++c) {
                bra.bounds.push_back(c * size);
                ket.bounds.push_back(c * size);
            }
            ClassTails tails{.values = vec<f64>(10 * n_k * n_degrees), .n_k = n_k, .n_degrees = n_degrees};
            for (usize c = 0; c < 10; ++c) {
                const f64 decay = rate(random), height = scale(random);
                for (usize i = 0; i < n_k * n_degrees; ++i) {
                    tails.values[c * n_k * n_degrees + i] = std::exp(height - decay * static_cast<f64>(i % n_degrees));
                }
            }
            const vec<f64> norms(n_k, 1.0);
            const auto     cost = [&](const vec<GemmBlock>& blocks) {
                f64 total = 0.0;
                for (const GemmBlock& b : blocks) {
                    total += gemm_cost_us(b.bra_count, b.ket_count, static_cast<f64>(n_k * b.degrees * (b.degrees + 1)));
                }
                return total;
            };
            const auto plan = [&](const DegreeClasses& u, const DegreeClasses& v) {
                return plan_gemm_blocks(u, v, tails, norms, 0, n_k, 1e-9);
            };
            const vec<GemmBlock> best     = plan(bra, ket);
            f64                  separate = 0.0;
            usize                most     = 0;
            for (usize b = 0; b < 5; ++b) {
                for (usize c = 0; c < 5; ++c) {
                    const vec<GemmBlock> one = plan({.bounds = {bra.bounds[b], bra.bounds[b + 1]}, .first_id = b},
                                                    {.bounds = {ket.bounds[c], ket.bounds[c + 1]}, .first_id = 5 + c});
                    separate += cost(one);
                    most = std::max(most, one.empty() ? 0 : one[0].degrees);
                }
            }
            const f64 joined = most == 0 ? 0.0 : cost({{0, 5 * size, 0, 5 * size, most}});
            expect(cost(best) <= separate * 1.0000001 && cost(best) <= joined * 1.0000001, "cheapest cut");
        }
    }

} // namespace

int main() {
    operator_norms();
    bounds();
    blocks();
    cheapest_cut();
    if (failures != 0) {
        std::cerr << failures << " checks failed\n";
        return 1;
    }
    std::cout << "degree truncation: ok\n";
    return 0;
}

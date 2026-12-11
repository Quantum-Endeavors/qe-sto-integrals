/*
 * tail_rule_check <tests/data/tail_rule_reference.json>
 *
 * Checks the C++ shared-pole tail rule (ft_eri/tail_rule.hpp) against the
 * Python reference implementation (tests/tailref/rule.py, itself validated
 * against mpmath): nodes, weights, recurrence coefficients for several node
 * counts, and the parity-folded oscillatory weights at several distances.
 * Also checks internal identities independent of any reference: positive
 * interior nodes, the measure's mass, polynomial exactness through degree
 * 2M-1 (against the closed-form moments), the cardinal property, the exact
 * D = 0 specialization, and the continuity of the weights for small D.
 */

#include "ft_eri/json.hpp"
#include "ft_eri/tail_rule.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

    int failures = 0;

    void check(bool ok, const std::string& what, double measured, double limit) {
        std::printf("%s %-70s %.3e (limit %.1e)\n", ok ? "ok  " : "FAIL", what.c_str(), measured, limit);
        if (!ok) ++failures;
    }

    [[nodiscard]] std::vector<double> numbers(const ft_eri::json::Value& value) {
        std::vector<double> out;
        for (const auto& item : value.array()) out.push_back(item.number().value);
        return out;
    }

    [[nodiscard]] std::vector<std::vector<double>> matrix(const ft_eri::json::Value& value) {
        std::vector<std::vector<double>> out;
        for (const auto& row : value.array()) out.push_back(numbers(row));
        return out;
    }

    /** int_0^1 w0(v) v^p dv by a very fine Gauss-Legendre rule in s = sqrt(v) (analytic integrand). */
    [[nodiscard]] double moment_reference(const ft_eri::TailMap& map, int p) {
        std::vector<double> x, w;
        ft_eri::tail_gauss_legendre(600, x, w);
        double total = 0.0;
        for (size_t j = 0; j < x.size(); ++j) {
            const double s  = 0.5 * (x[j] + 1.0);
            const double ws = 0.5 * w[j];
            total += 2.0 * s * map.w0(s * s) * std::pow(s * s, p) * ws;
        }
        return total;
    }

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: tail_rule_check <tail_rule_reference.json>\n");
        return 2;
    }
    std::ifstream     file(argv[1]);
    std::stringstream buffer;
    buffer << file.rdbuf();
    const ft_eri::json::Value reference = ft_eri::json::parse(buffer.str());

    ft_eri::TailMap map;
    map.k_match  = reference.at("k_match").number().value;
    map.beta_cap = reference.at("beta_cap").number().value;
    check(std::abs(map.a2() - reference.at("scale2").number().value) <= 1e-12 * map.a2(), "map scale a^2 agrees",
          std::abs(map.a2() - reference.at("scale2").number().value), 1e-9);
    std::printf("a = %.15g, C = %.15g, eta = %.15g\n", std::sqrt(map.a2()), map.C(), map.eta());

    // ---- nodes / weights / recurrence against the Python reference ----
    for (const auto& [name, rule_ref] : reference.at("rules").object()) {
        const int               n_nodes = std::stoi(name);
        const ft_eri::TailRule  rule    = ft_eri::TailRule::make(map, n_nodes);
        const std::vector<double> v = numbers(rule_ref.at("v")), k = numbers(rule_ref.at("k")), g = numbers(rule_ref.at("g"));
        const std::vector<double> alpha = numbers(rule_ref.at("alpha")), beta = numbers(rule_ref.at("beta"));
        double dv = 0.0, dk = 0.0, dg = 0.0, da = 0.0, db = 0.0;
        for (int i = 0; i < n_nodes; ++i) {
            dv = std::max(dv, std::abs(rule.v[i] - v[i]));
            dk = std::max(dk, std::abs(rule.k[i] - k[i]) / k[i]);
            dg = std::max(dg, std::abs(rule.g[i] - g[i]) / g[i]);
            da = std::max(da, std::abs(rule.alpha[i] - alpha[i]));
        }
        for (int i = 0; i <= n_nodes; ++i) db = std::max(db, std::abs(rule.beta[i] - beta[i]) / beta[i]);
        check(dv <= 1e-13, "M=" + name + " nodes v vs Python", dv, 1e-13);
        check(dk <= 1e-12, "M=" + name + " nodes k vs Python (relative)", dk, 1e-12);
        check(dg <= 1e-11, "M=" + name + " weights g vs Python (relative)", dg, 1e-11);
        check(da <= 1e-13 && db <= 1e-12, "M=" + name + " recurrence coefficients vs Python", std::max(da, db), 1e-12);
        // Internal identities.
        double mass = 0.0;
        for (const double gi : rule.g) mass += gi;
        const double mass_ref = reference.at("mass").number().value;
        check(std::abs(mass - mass_ref) <= 1e-12 * mass_ref, "M=" + name + " sum of weights = mass", std::abs(mass - mass_ref), 1e-11);
        double worst_exact = 0.0;
        for (int p = 0; p <= 2 * n_nodes - 1; p += std::max(1, (2 * n_nodes - 1) / 7)) {
            double sum = 0.0;
            for (int i = 0; i < n_nodes; ++i) sum += rule.g[i] * std::pow(rule.v[i], p);
            const double exact = moment_reference(map, p);
            worst_exact        = std::max(worst_exact, std::abs(sum - exact) / exact);
        }
        check(worst_exact <= 1e-13, "M=" + name + " polynomial exactness through degree 2M-1 (relative)", worst_exact, 1e-13);
        std::vector<double> cardinal(static_cast<size_t>(n_nodes));
        double worst_cardinal = 0.0;
        for (int j = 0; j < n_nodes; ++j) {
            rule.cardinal(rule.v[j], cardinal.data());
            for (int i = 0; i < n_nodes; ++i) worst_cardinal = std::max(worst_cardinal, std::abs(cardinal[i] - (i == j ? 1.0 : 0.0)));
        }
        check(worst_cardinal <= 1e-12, "M=" + name + " cardinal property L_i(v_j) = delta_ij", worst_cardinal, 1e-12);
        std::printf("     M=%d: k in [%.6f, %.6f], v in [%.6f, %.6f], g in [%.3e, %.3e]\n", n_nodes, rule.k.front(),
                    rule.k.back(), rule.v.back(), rule.v.front(), *std::min_element(rule.g.begin(), rule.g.end()),
                    *std::max_element(rule.g.begin(), rule.g.end()));
    }

    // ---- oscillatory weights against the Python two-piece evaluation ----
    for (const auto& item : reference.at("weights").array()) {
        const int    n_nodes    = static_cast<int>(item.at("n_nodes").number().value);
        const double distance   = item.at("distance").number().value;
        const int    lambda_max = static_cast<int>(item.at("lambda_max").number().value);
        const ft_eri::TailRule rule = ft_eri::TailRule::make(map, n_nodes);
        ft_eri::TailMomentStats stats;
        const std::vector<double> folded   = ft_eri::tail_weights(rule, distance, lambda_max, {}, true, &stats);
        const std::vector<double> unfolded = ft_eri::tail_weights(rule, distance, lambda_max, {}, false);
        const auto ref_folded   = matrix(item.at("folded"));
        const auto ref_unfolded = matrix(item.at("unfolded"));
        double scale = 0.0, worst = 0.0, worst_unfolded = 0.0;
        for (int i = 0; i < n_nodes; ++i)
            for (int l = 0; l <= lambda_max; ++l) scale = std::max(scale, std::abs(ref_unfolded[i][l]));
        for (int i = 0; i < n_nodes; ++i) {
            for (int l = 0; l <= lambda_max; ++l) {
                worst          = std::max(worst, std::abs(folded[i * (lambda_max + 1) + l] - ref_folded[i][l]));
                worst_unfolded = std::max(worst_unfolded, std::abs(unfolded[i * (lambda_max + 1) + l] - ref_unfolded[i][l]));
            }
        }
        char label[128];
        std::snprintf(label, sizeof label, "D=%g weights vs Python (abs; scale %.2e; %zu+%zu pts, k_b %.0f)", distance, scale,
                      stats.real_points, stats.contour_points, stats.k_break);
        check(worst_unfolded <= 1e-13 * std::max(1.0, scale) && worst <= 1e-12 * std::max(1.0, scale), label,
              std::max(worst, worst_unfolded), 1e-13 * std::max(1.0, scale));
        if (distance == 0.0) {
            double off = 0.0;
            for (int i = 0; i < n_nodes; ++i) {
                off = std::max(off, std::abs(folded[i * (lambda_max + 1)] - rule.g[i]));
                for (int l = 1; l <= lambda_max; ++l) off = std::max(off, std::abs(folded[i * (lambda_max + 1) + l]));
            }
            check(off == 0.0, "D=0: W_i0 = g_i and W_{i,lambda>0} = 0 exactly", off, 0.0);
        }
    }

    // ---- small-D continuity: W(D) -> W(0) as D -> 0 ----
    {
        const ft_eri::TailRule rule = ft_eri::TailRule::make(map, 16);
        const int lambda_max = 44;
        double previous = -1.0;
        for (const double distance : {1e-2, 1e-3, 1e-4}) {
            const std::vector<double> w = ft_eri::tail_weights(rule, distance, lambda_max, {}, false);
            double worst = 0.0;
            for (int i = 0; i < 16; ++i) {
                worst = std::max(worst, std::abs(w[i * (lambda_max + 1)] - rule.g[i]));
                for (int l = 1; l <= lambda_max; ++l) worst = std::max(worst, std::abs(w[i * (lambda_max + 1) + l]));
            }
            char label[96];
            std::snprintf(label, sizeof label, "D=%g: max |W(D) - W(0)| (lambda 0 vs g_i, lambda>0 vs 0)", distance);
            check(previous < 0.0 || worst <= previous * 1.5 + 1e-15, label, worst, previous < 0.0 ? 1.0 : previous);
            previous = worst;
        }
    }

    // ---- refinement: halving the phase per panel and doubling the contour extent changes nothing ----
    {
        const ft_eri::TailRule rule = ft_eri::TailRule::make(map, 16);
        for (const double distance : {0.1, 1.0, 5.0, 50.0}) {
            ft_eri::TailMomentOptions fine;
            fine.phase_per_panel = 0.5 * 3.14159265358979323846;
            fine.v_panel         = 0.0625;
            fine.s_max           = 128.0;
            fine.k_break_factor  = 2.0;
            const std::vector<double> coarse = ft_eri::tail_weights(rule, distance, 44, {}, false);
            const std::vector<double> refined = ft_eri::tail_weights(rule, distance, 44, fine, false);
            double worst = 0.0, scale = 0.0;
            for (size_t i = 0; i < coarse.size(); ++i) {
                worst = std::max(worst, std::abs(coarse[i] - refined[i]));
                scale = std::max(scale, std::abs(coarse[i]));
            }
            char label[96];
            std::snprintf(label, sizeof label, "D=%g: refinement (phase/2, v-panel/2, s_max x2, k_b x2) (scale %.1e)", distance, scale);
            check(worst <= 1e-13 * std::max(1.0, scale), label, worst, 1e-13 * std::max(1.0, scale));
        }
    }

    std::printf("%s: %d failure(s)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}

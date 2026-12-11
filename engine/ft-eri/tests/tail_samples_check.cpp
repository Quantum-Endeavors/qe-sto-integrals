/*
 * tail_samples_check <plan.json> <tail_sto_reference.json>
 *
 * The exact same-centre sample evaluator (ft_eri/tail_samples.hpp):
 *  1. sto_radial_transform against the 40-digit mpmath reference table
 *     (tests/tailref, the complex-Laplace form of the exact transform);
 *  2. the evaluator at the LOW-BAND Filon nodes against the generator's own
 *     payload rows of every same-centre component of the plan — the
 *     convention check (normalization, azimuthal coefficient, projection
 *     integral, degree layout) against the production numerics, which are
 *     validated against the original Python implementation;
 *  3. with a 16-node tail: the evaluator's tail rows against the generator
 *     run numerically on the same-centre blocks (tail_numeric_same_center),
 *     i.e. the refined-grid numerical generation at the tail nodes against
 *     the exact transform.
 */

#include "ft_eri/cache_assembly.hpp"
#include "ft_eri/generator.hpp"
#include "ft_eri/json.hpp"
#include "ft_eri/plan.hpp"
#include "ft_eri/rotation_source.hpp"
#include "ft_eri/tail_rule.hpp"
#include "ft_eri/tail_samples.hpp"

#include <cuda_runtime.h>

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
        std::printf("%s %-78s %.3e (limit %.1e)\n", ok ? "ok  " : "FAIL", what.c_str(), measured, limit);
        if (!ok) ++failures;
    }

    /** Compare the same-centre rows [row_begin, row_begin + n_rows) of the device payload with host samples. */
    void compare_rows(const ft_eri::AssembledCache& assembled, const cudax::DeviceBuf<f64>& payload,
                      const ft_eri::ExactTailSamples& samples, size_t row_begin, size_t n_rows, const std::string& label,
                      double limit) {
        std::vector<f64> host(payload.size());
        payload.copy_to_host(std::span<f64>{host});
        const ft_eri::CanonicalLayout& canon = assembled.canonical;
        double worst_rel = 0.0, worst_abs = 0.0, scale = 0.0;
        size_t compared = 0;
        for (size_t index = 0; index < samples.components.size(); ++index) {
            const size_t c        = static_cast<size_t>(samples.components[index]);
            const size_t n_values = static_cast<size_t>(canon.component_n_values[c]);
            const double* exact   = samples.values.data() + samples.offsets[index];
            const int64_t base    = canon.component_value_offsets[c] + static_cast<int64_t>(row_begin * n_values);
            for (size_t i = 0; i < n_rows; ++i) {
                for (size_t j = 0; j < n_values; ++j) {
                    const double generated = host[static_cast<size_t>(base) + i * n_values + j];
                    const double reference = exact[i * n_values + j];
                    scale                  = std::max(scale, std::abs(reference));
                    const double diff      = std::abs(generated - reference);
                    worst_abs              = std::max(worst_abs, diff);
                    if (std::abs(reference) > 1e-30) worst_rel = std::max(worst_rel, diff / std::abs(reference));
                    ++compared;
                }
            }
        }
        char text[160];
        std::snprintf(text, sizeof text, "%s: %zu values, max abs %.2e (scale %.1e), max rel", label.c_str(), compared,
                      worst_abs, scale);
        // Absolute-or-relative, like payload_check: tiny far multipoles come from cancelling O(1) sums.
        check(worst_abs <= limit * std::max(1.0, scale) || worst_rel <= limit, text, std::min(worst_rel, worst_abs / std::max(1.0, scale)), limit);
    }

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: tail_samples_check <plan.json> <tail_sto_reference.json>\n");
        return 2;
    }
    // ---- 1. the exact radial transform against mpmath ----
    {
        std::ifstream     file(argv[2]);
        std::stringstream buffer;
        buffer << file.rdbuf();
        const ft_eri::json::Value reference = ft_eri::json::parse(buffer.str());
        double worst = 0.0;
        size_t count = 0;
        for (const auto& row : reference.at("rows").array()) {
            const int    n     = static_cast<int>(row.at("n").number().value);
            const int    L     = static_cast<int>(row.at("L").number().value);
            const double beta  = row.at("beta").number().value;
            const double k     = row.at("k").number().value;
            const double value = row.at("value").number().value;
            const double ours  = ft_eri::sto_radial_transform(n, L, beta, k);
            worst              = std::max(worst, std::abs(ours - value) / std::abs(value));
            ++count;
        }
        check(worst <= 1e-13, "sto_radial_transform vs mpmath (40 digits), " + std::to_string(count) + " cases, max rel", worst, 1e-13);
    }

    const ft_eri::PlanData plan = ft_eri::load_plan(argv[1]);
    ft_eri::AssemblyOptions assembly;
    assembly.frame_columns = [](const double* directions, size_t n_frames, int lmax, int m_max) {
        return ft_eri::device_frame_rotation_columns(directions, n_frames, lmax, m_max);
    };

    // ---- 2. low band: exact evaluator at the Filon nodes vs the generated payload ----
    {
        const ft_eri::AssembledCache assembled = ft_eri::assemble_cache(plan, assembly);
        const cudax::DeviceBuf<f64>  payload   = ft_eri::generate_payload(plan, assembled);
        std::vector<double>          ones(assembled.grid.n_nodes, 1.0);
        const ft_eri::ExactTailSamples samples = ft_eri::exact_same_center_samples(plan, assembled, assembled.grid.k, ones);
        // The production grid (radial_panels x radial_order on [0, r_max], r_max set by
        // the block's most diffuse pair) carries the real-space floor measured during development, which
        // for a very compact function sharing a block with diffuse ones reaches 1e-5
        // relative on its rows (water_dzp's zeta = 10.5 1s); this measures that floor
        // on the same-centre rows and checks the evaluator's conventions (a wrong one
        // would be O(1)). The tail rows below are the precision check.
        compare_rows(assembled, payload, samples, 0, assembled.grid.n_nodes,
                     "low band: exact same-centre evaluator vs generator payload on the PRODUCTION grid (its own floor; " + std::to_string(samples.components.size()) + " components)", 1e-4);
    }

    // ---- 3. tail: exact rows vs the numerical generator at the tail nodes ----
    {
        ft_eri::TailMap map;
        map.k_match = plan.options.k_max_value();
        const ft_eri::TailRule rule = ft_eri::TailRule::make(map, 16);
        assembly.tail               = &rule;
        const ft_eri::AssembledCache assembled = ft_eri::assemble_cache(plan, assembly);
        for (const double phase : {8.0 * 3.14159265358979323846, 4.0 * 3.14159265358979323846, 2.0 * 3.14159265358979323846,
                                   3.14159265358979323846}) {
            ft_eri::GeneratorOptions options;
            options.tail_numeric_same_center = true;
            options.tail_phase_per_panel     = phase;
            ft_eri::GeneratorReport     report;
            const cudax::DeviceBuf<f64> payload = ft_eri::generate_payload(plan, assembled, options, &report);
            const ft_eri::ExactTailSamples samples = ft_eri::exact_same_center_tail_samples(plan, assembled, rule);
            char label[160];
            std::snprintf(label, sizeof label, "tail (phase %.2f pi per panel, n_r max %zu): numerical same-centre rows vs exact", phase / 3.14159265358979323846, report.tail_n_r_max);
            // 8 pi per panel is outside the production range (it loses ~1e-9): informational.
            compare_rows(assembled, payload, samples, assembled.n_low(), assembled.n_tail(), label, phase > 13.0 ? 1e-7 : 1e-10);
        }
    }

    std::printf("%s: %d failure(s)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}

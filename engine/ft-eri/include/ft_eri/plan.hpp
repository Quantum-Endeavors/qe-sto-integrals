#pragma once

/*
 * Plan parsing.
 *
 * A plan is a JSON document (docs/plan-format.md): centres (bohr), orbitals
 * (alpha or zeta in bohr^-1), optional cross-check counts, and an "options"
 * object. Normalization: centres sorted by id, orbitals by index, the STO
 * normalization, the result-defining options with their defaults. The
 * definition hash is SHA-256 of json.dumps(definition, sort_keys=True,
 * separators=(",", ":")) with Python's number formatting, so it is the same
 * for an independent Python implementation (tests/ft_plan_hash pins it).
 */

#include "ft_eri/json.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ft_eri {

    /** A result-defining option as the plan wrote it: value plus literal kind (int or float). */
    struct OptionValue {
        double value      = 0.0;
        bool   is_integer = false;

        [[nodiscard]] int64_t as_int() const noexcept { return static_cast<int64_t>(value); }
        [[nodiscard]] std::string python_repr() const;
    };

    /**
     * The nine result-defining options
     * with their defaults, plus omega: 0 (or absent) is 1/r, omega > 0 the long-range operator
     * erf(omega r)/r. omega enters the definition hash only when it is positive, so every 1/r
     * plan keeps its hash. Execution-only options are accepted and dropped,
     * unknown or retired option names are rejected.
     */
    struct NumericalOptions {
        OptionValue lmax{22.0, true};
        OptionValue k_max{40.0, false};
        OptionValue k_scale{8.0, false};
        OptionValue k_nodes{96.0, true};
        OptionValue projection_n_u{48.0, true};
        OptionValue radial_panels{24.0, true};
        OptionValue radial_order{16.0, true};
        OptionValue tail_exponent{30.0, false};
        OptionValue becke_iterations{3.0, true};
        OptionValue omega{0.0, false};

        [[nodiscard]] int    lmax_value() const noexcept { return static_cast<int>(lmax.value); }
        [[nodiscard]] double k_max_value() const noexcept { return k_max.value; }
        [[nodiscard]] double k_scale_value() const noexcept { return k_scale.value; }
        [[nodiscard]] int    k_nodes_value() const noexcept { return static_cast<int>(k_nodes.value); }
        [[nodiscard]] int    projection_n_u_value() const noexcept { return static_cast<int>(projection_n_u.value); }
        [[nodiscard]] int    radial_panels_value() const noexcept { return static_cast<int>(radial_panels.value); }
        [[nodiscard]] int    radial_order_value() const noexcept { return static_cast<int>(radial_order.value); }
        [[nodiscard]] double tail_exponent_value() const noexcept { return tail_exponent.value; }
        [[nodiscard]] int    becke_iterations_value() const noexcept { return static_cast<int>(becke_iterations.value); }

        [[nodiscard]] double omega_value() const noexcept { return omega.value; }
        [[nodiscard]] bool   long_range() const noexcept { return omega.value > 0.0; }

        /** json.dumps(numerical_metadata(), sort_keys=True, separators=(",", ":")). */
        [[nodiscard]] std::string canonical_json() const;
    };

    struct PlanData {
        std::vector<int32_t> center_ids;        // sorted ascending
        std::vector<int16_t> center_elements;
        std::vector<double>  center_coordinates; // [n_centers][3], bohr

        std::vector<int32_t> orbital_indices;    // 0..N-1
        std::vector<int32_t> orbital_center_rows;
        std::vector<int32_t> orbital_center_ids;
        std::vector<int16_t> orbital_n;
        std::vector<int16_t> orbital_l;
        std::vector<int16_t> orbital_m;
        std::vector<double>  orbital_alphas;
        std::vector<double>  orbital_norms;

        NumericalOptions options;
        std::string      definition_sha256;

        [[nodiscard]] size_t n_centers() const noexcept { return center_ids.size(); }
        [[nodiscard]] size_t n_orbitals() const noexcept { return orbital_indices.size(); }
        [[nodiscard]] const double* center(size_t row) const noexcept { return center_coordinates.data() + 3 * row; }
    };

    /** Parse and validate a plan document; `warn_missing_options` receives the warning text. */
    [[nodiscard]] PlanData parse_plan(const json::Value& plan, std::string* warning = nullptr);

    /** Read, parse and validate a plan file. */
    [[nodiscard]] PlanData load_plan(const std::string& path, std::string* warning = nullptr);

    /** The exact bytes hashed for this plan's definition_sha256. */
    [[nodiscard]] std::string canonical_definition_json(const PlanData& plan);

} // namespace ft_eri

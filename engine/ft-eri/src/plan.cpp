#include "ft_eri/plan.hpp"

#include "ft_eri/python_repr.hpp"
#include "ft_eri/sha256.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace ft_eri {

    namespace {

        constexpr const char* kRetiredOptions[] = {"k_panels", "k_order", "projection_n_phi",
                                                   "gpu_radial_chunk", "gpu_pair_batch", "gpu_device"};
        constexpr const char* kExecutionOptions[] = {"backend",       "product_batch_size", "chunk_values",
                                                     "build_workers", "blas_threads",       "overwrite",
                                                     "progress",      "check_finite"};
        constexpr const char* kResultOptions[] = {"lmax",          "k_max",         "k_scale",
                                                  "k_nodes",       "projection_n_u", "radial_panels",
                                                  "radial_order",  "tail_exponent", "becke_iterations",
                                                  "omega"};

        [[nodiscard]] int64_t require_int(const json::Value& value, const char* what) {
            if (!value.is_number()) {
                throw std::runtime_error(std::string{what} + " must be a number");
            }
            const json::Number& number = value.number();
            if (number.is_integer) {
                return number.integer;
            }
            // Python's int() truncates a float; plans never do this, so reject
            // anything that is not an exact integer rather than guess.
            if (number.value != std::floor(number.value)) {
                throw std::runtime_error(std::string{what} + " must be an integer");
            }
            return static_cast<int64_t>(number.value);
        }

        [[nodiscard]] double require_float(const json::Value& value, const char* what) {
            if (!value.is_number()) {
                throw std::runtime_error(std::string{what} + " must be a number");
            }
            return value.number().value;
        }

        [[nodiscard]] OptionValue option_from(const json::Value& value, const char* name) {
            if (value.is_bool()) {
                throw std::runtime_error(std::string{"option '"} + name + "' must be a number");
            }
            if (!value.is_number()) {
                throw std::runtime_error(std::string{"option '"} + name + "' must be a number");
            }
            return OptionValue{value.number().value, value.number().is_integer};
        }

        [[nodiscard]] NumericalOptions parse_options(const json::Value& plan, std::string* warning) {
            NumericalOptions options;
            if (!plan.contains("options") || plan.at("options").is_null()) {
                if (warning != nullptr) {
                    *warning = "plan has no 'options' object; using the default resolution";
                }
                return options;
            }
            const json::Value& raw = plan.at("options");
            if (!raw.is_object()) {
                throw std::runtime_error("plan['options'] must be a mapping");
            }
            std::vector<std::string> retired, unknown;
            for (const auto& [name, value] : raw.object()) {
                const bool is_retired = std::find(std::begin(kRetiredOptions), std::end(kRetiredOptions), name)
                                        != std::end(kRetiredOptions);
                const bool is_execution = std::find(std::begin(kExecutionOptions), std::end(kExecutionOptions), name)
                                          != std::end(kExecutionOptions);
                const bool is_result = std::find(std::begin(kResultOptions), std::end(kResultOptions), name)
                                       != std::end(kResultOptions);
                if (is_retired) {
                    retired.push_back(name);
                } else if (!is_execution && !is_result) {
                    unknown.push_back(name);
                }
            }
            if (!retired.empty()) {
                std::string list;
                for (const auto& name : retired) list += (list.empty() ? "" : ", ") + name;
                throw std::runtime_error("plan option(s) [" + list
                                         + "] belong to the retired dense cache format (<= 5) and are not reinterpreted");
            }
            if (!unknown.empty()) {
                std::string list;
                for (const auto& name : unknown) list += (list.empty() ? "" : ", ") + name;
                throw std::runtime_error("unknown plan option(s): [" + list + "]");
            }
            const auto take = [&](const char* name, OptionValue& target) {
                if (raw.contains(name)) {
                    target = option_from(raw.at(name), name);
                }
            };
            take("lmax", options.lmax);
            take("k_max", options.k_max);
            take("k_scale", options.k_scale);
            take("k_nodes", options.k_nodes);
            take("projection_n_u", options.projection_n_u);
            take("radial_panels", options.radial_panels);
            take("radial_order", options.radial_order);
            take("tail_exponent", options.tail_exponent);
            take("becke_iterations", options.becke_iterations);
            take("omega", options.omega);

            // PairCacheOptions.validate()
            using Named = std::pair<const char*, const OptionValue*>;
            if (options.lmax.value < 0) throw std::runtime_error("lmax must be non-negative");
            for (const Named& named : {Named{"k_nodes", &options.k_nodes}, Named{"projection_n_u", &options.projection_n_u},
                                       Named{"radial_panels", &options.radial_panels}, Named{"radial_order", &options.radial_order}}) {
                if (named.second->value <= 0) throw std::runtime_error(std::string{named.first} + " must be positive");
            }
            if (options.k_nodes.value < 2) throw std::runtime_error("k_nodes must be at least 2");
            if (!(options.k_max.value > 0.0)) throw std::runtime_error("k_max must be positive");
            if (!(options.k_scale.value > 0.0)) throw std::runtime_error("k_scale must be positive");
            if (!(options.tail_exponent.value > 0.0)) throw std::runtime_error("tail_exponent must be positive");
            if (!(options.omega.value >= 0.0) || !std::isfinite(options.omega.value)) {
                throw std::runtime_error("omega must be non-negative (0 = the full 1/r operator)");
            }
            if (options.becke_iterations.value < 0) throw std::runtime_error("becke_iterations must be non-negative");
            for (const Named& named : {Named{"lmax", &options.lmax}, Named{"k_nodes", &options.k_nodes},
                                       Named{"projection_n_u", &options.projection_n_u}, Named{"radial_panels", &options.radial_panels},
                                       Named{"radial_order", &options.radial_order}, Named{"becke_iterations", &options.becke_iterations}}) {
                if (named.second->value != std::floor(named.second->value)) {
                    throw std::runtime_error(std::string{named.first} + " must be an integer");
                }
            }
            return options;
        }

    } // namespace

    std::string OptionValue::python_repr() const {
        return is_integer ? python_int_repr(static_cast<int64_t>(value)) : python_float_repr(value);
    }

    std::string NumericalOptions::canonical_json() const {
        // Keys sorted, as json.dumps(sort_keys=True) orders them.
        std::string out = "{";
        out += "\"becke_iterations\":" + becke_iterations.python_repr();
        out += ",\"k_max\":" + k_max.python_repr();
        out += ",\"k_nodes\":" + k_nodes.python_repr();
        out += ",\"k_scale\":" + k_scale.python_repr();
        out += ",\"lmax\":" + lmax.python_repr();
        if (long_range()) {
            out += ",\"omega\":" + omega.python_repr();
        }
        out += ",\"projection_n_u\":" + projection_n_u.python_repr();
        out += ",\"radial_order\":" + radial_order.python_repr();
        out += ",\"radial_panels\":" + radial_panels.python_repr();
        out += ",\"tail_exponent\":" + tail_exponent.python_repr();
        out += "}";
        return out;
    }

    std::string canonical_definition_json(const PlanData& plan) {
        std::string out = "{\"center_coordinates\":[";
        for (size_t row = 0; row < plan.n_centers(); ++row) {
            if (row) out += ",";
            out += "[" + python_float_repr(plan.center_coordinates[3 * row]) + ","
                   + python_float_repr(plan.center_coordinates[3 * row + 1]) + ","
                   + python_float_repr(plan.center_coordinates[3 * row + 2]) + "]";
        }
        const auto int_list = [](const auto& values) {
            std::string text = "[";
            for (size_t i = 0; i < values.size(); ++i) {
                if (i) text += ",";
                text += std::to_string(static_cast<int64_t>(values[i]));
            }
            return text + "]";
        };
        const auto float_list = [](const std::vector<double>& values) {
            std::string text = "[";
            for (size_t i = 0; i < values.size(); ++i) {
                if (i) text += ",";
                text += python_float_repr(values[i]);
            }
            return text + "]";
        };
        out += "],\"center_elements\":" + int_list(plan.center_elements);
        out += ",\"center_ids\":" + int_list(plan.center_ids);
        out += ",\"numerical_options\":" + plan.options.canonical_json();
        out += ",\"orbital_alphas\":" + float_list(plan.orbital_alphas);
        out += ",\"orbital_center_ids\":" + int_list(plan.orbital_center_ids);
        out += ",\"orbital_indices\":" + int_list(plan.orbital_indices);
        out += ",\"orbital_l\":" + int_list(plan.orbital_l);
        out += ",\"orbital_m\":" + int_list(plan.orbital_m);
        out += ",\"orbital_n\":" + int_list(plan.orbital_n);
        out += "}";
        return out;
    }

    PlanData parse_plan(const json::Value& plan, std::string* warning) {
        if (!plan.is_object()) {
            throw std::runtime_error("plan must be a mapping");
        }
        if (!plan.contains("centers") || !plan.contains("orbitals")) {
            throw std::runtime_error("plan must contain 'centers' and 'orbitals'");
        }
        PlanData data;
        data.options = parse_options(plan, warning);

        // ---- centres, sorted by id ------------------------------------------
        struct Center {
            int64_t             id;
            int16_t             element;
            std::array<double, 3> xyz;
        };
        std::vector<Center> centers;
        for (const json::Value& item : plan.at("centers").array()) {
            Center center;
            center.id      = require_int(item.at("center_id"), "center_id");
            center.element = item.contains("element") ? static_cast<int16_t>(require_int(item.at("element"), "element")) : 0;
            const json::Array& coordinates = item.at("coordinates").array();
            if (coordinates.size() != 3) {
                throw std::runtime_error("each center must have exactly three coordinates");
            }
            for (size_t axis = 0; axis < 3; ++axis) {
                center.xyz[axis] = require_float(coordinates[axis], "coordinate");
                if (!std::isfinite(center.xyz[axis])) {
                    throw std::runtime_error("center coordinates must be finite");
                }
            }
            centers.push_back(center);
        }
        if (centers.empty()) {
            throw std::runtime_error("plan contains no centers");
        }
        std::stable_sort(centers.begin(), centers.end(), [](const Center& a, const Center& b) { return a.id < b.id; });
        std::unordered_map<int64_t, int32_t> row_of_id;
        for (size_t row = 0; row < centers.size(); ++row) {
            if (!row_of_id.emplace(centers[row].id, static_cast<int32_t>(row)).second) {
                throw std::runtime_error("center_id values must be unique");
            }
            data.center_ids.push_back(static_cast<int32_t>(centers[row].id));
            data.center_elements.push_back(centers[row].element);
            data.center_coordinates.insert(data.center_coordinates.end(), centers[row].xyz.begin(), centers[row].xyz.end());
        }

        // ---- orbitals, sorted by index ----------------------------------------
        struct Orbital {
            int64_t index, center_id, n, l, m;
            double  alpha;
        };
        std::vector<Orbital> orbitals;
        for (const json::Value& item : plan.at("orbitals").array()) {
            Orbital orbital;
            orbital.index     = require_int(item.at("orbital_index"), "orbital_index");
            orbital.center_id = require_int(item.at("center_id"), "center_id");
            orbital.n         = require_int(item.at("n"), "n");
            orbital.l         = require_int(item.at("l"), "l");
            orbital.m         = require_int(item.at("m"), "m");
            const bool has_alpha = item.contains("alpha");
            const bool has_zeta  = item.contains("zeta");
            if (has_alpha && has_zeta) {
                const double alpha = require_float(item.at("alpha"), "alpha");
                const double zeta  = require_float(item.at("zeta"), "zeta");
                if (alpha != zeta) {
                    throw std::runtime_error("an orbital supplies conflicting 'alpha' and 'zeta' values");
                }
                orbital.alpha = alpha;
            } else if (has_alpha) {
                orbital.alpha = require_float(item.at("alpha"), "alpha");
            } else if (has_zeta) {
                orbital.alpha = require_float(item.at("zeta"), "zeta");
            } else {
                throw std::runtime_error("each orbital must supply 'alpha' or 'zeta'");
            }
            orbitals.push_back(orbital);
        }
        if (orbitals.empty()) {
            throw std::runtime_error("plan contains no orbitals");
        }
        std::stable_sort(orbitals.begin(), orbitals.end(),
                         [](const Orbital& a, const Orbital& b) { return a.index < b.index; });
        for (size_t i = 0; i < orbitals.size(); ++i) {
            const Orbital& o = orbitals[i];
            if (o.index != static_cast<int64_t>(i)) {
                throw std::runtime_error("orbital_index values must be contiguous 0, 1, ..., N-1");
            }
            const auto row = row_of_id.find(o.center_id);
            if (row == row_of_id.end()) {
                throw std::runtime_error("orbital refers to unknown center_id " + std::to_string(o.center_id));
            }
            if (o.n < 1) throw std::runtime_error("all principal quantum numbers n must be positive");
            if (o.l < 0) throw std::runtime_error("all angular degrees l must be non-negative");
            if (std::abs(o.m) > o.l) throw std::runtime_error("every orbital must satisfy |m| <= l");
            if (o.n <= o.l) throw std::runtime_error("this STO convention requires n > l");
            if (!std::isfinite(o.alpha) || o.alpha <= 0.0) {
                throw std::runtime_error("all alpha values must be finite and positive");
            }
            data.orbital_indices.push_back(static_cast<int32_t>(o.index));
            data.orbital_center_ids.push_back(static_cast<int32_t>(o.center_id));
            data.orbital_center_rows.push_back(row->second);
            data.orbital_n.push_back(static_cast<int16_t>(o.n));
            data.orbital_l.push_back(static_cast<int16_t>(o.l));
            data.orbital_m.push_back(static_cast<int16_t>(o.m));
            data.orbital_alphas.push_back(o.alpha);
        }
        const size_t n = orbitals.size();
        if (plan.contains("n_basis_functions")
            && require_int(plan.at("n_basis_functions"), "n_basis_functions") != static_cast<int64_t>(n)) {
            throw std::runtime_error("n_basis_functions does not match the orbital definitions");
        }
        const int64_t expected_pairs = static_cast<int64_t>(n) * static_cast<int64_t>(n + 1) / 2;
        if (plan.contains("n_pairs") && require_int(plan.at("n_pairs"), "n_pairs") != expected_pairs) {
            throw std::runtime_error("n_pairs must be N(N+1)/2 = " + std::to_string(expected_pairs));
        }

        // Radial normalization for orthonormal spherical harmonics:
        // N = [(2 alpha)^(2n+1) / Gamma(2n+1)]^(1/2), evaluated in logs like the builder.
        data.orbital_norms.resize(n);
        for (size_t i = 0; i < n; ++i) {
            const double nf       = static_cast<double>(data.orbital_n[i]);
            const double log_norm = 0.5 * ((2.0 * nf + 1.0) * std::log(2.0 * data.orbital_alphas[i])
                                           - std::lgamma(2.0 * nf + 1.0));
            data.orbital_norms[i] = std::exp(log_norm);
        }

        data.definition_sha256 = Sha256::hex(canonical_definition_json(data));
        return data;
    }

    PlanData load_plan(const std::string& path, std::string* warning) {
        std::ifstream file(path);
        if (!file) {
            throw std::runtime_error("cannot open plan file " + path);
        }
        std::stringstream buffer;
        buffer << file.rdbuf();
        const json::Value document = json::parse(buffer.str());
        return parse_plan(document, warning);
    }

} // namespace ft_eri

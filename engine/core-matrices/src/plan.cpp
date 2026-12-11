#include "sto_core/plan.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace sto_core {

namespace {

double log_gamma(double x) { return std::lgamma(x); }

} // namespace

PlanData parse_plan(const nlohmann::json& plan, const CoreMatrixOptions& /*options*/) {
    PlanData data;

    if (!plan.contains("centers") || !plan.contains("orbitals")) {
        throw std::invalid_argument("plan must contain 'centers' and 'orbitals'");
    }

    // Centers, sorted by center_id (matches Python's parse_plan).
    std::vector<nlohmann::json> centers_raw = plan.at("centers").get<std::vector<nlohmann::json>>();
    std::sort(centers_raw.begin(), centers_raw.end(), [](const auto& a, const auto& b) {
        return a.at("center_id").template get<int>() < b.at("center_id").template get<int>();
    });
    if (centers_raw.empty()) {
        throw std::invalid_argument("plan contains no centers");
    }

    std::map<int, int> center_id_to_row;
    for (const auto& item : centers_raw) {
        int center_id = item.at("center_id").get<int>();
        int row = static_cast<int>(data.center_ids.size());
        center_id_to_row[center_id] = row;
        data.center_ids.push_back(center_id);
        data.center_elements.push_back(item.at("element").get<int>());
        const auto& coords = item.at("coordinates");
        for (int k = 0; k < 3; ++k) {
            data.center_coordinates.push_back(coords.at(k).get<double>());
        }
    }

    // Orbitals, sorted by orbital_index (must be 0..N-1, per the plan contract).
    std::vector<nlohmann::json> orbitals_raw = plan.at("orbitals").get<std::vector<nlohmann::json>>();
    std::sort(orbitals_raw.begin(), orbitals_raw.end(), [](const auto& a, const auto& b) {
        return a.at("orbital_index").template get<int>() < b.at("orbital_index").template get<int>();
    });
    if (orbitals_raw.empty()) {
        throw std::invalid_argument("plan contains no orbitals");
    }

    for (const auto& item : orbitals_raw) {
        int center_id = item.at("center_id").get<int>();
        auto it = center_id_to_row.find(center_id);
        if (it == center_id_to_row.end()) {
            throw std::invalid_argument("orbital refers to unknown center_id");
        }
        data.orbital_center_rows.push_back(it->second);
        int n = item.at("n").get<int>();
        int l = item.at("l").get<int>();
        int m = item.at("m").get<int>();
        double alpha = item.contains("alpha") ? item.at("alpha").get<double>() : item.at("zeta").get<double>();
        data.orbital_n.push_back(n);
        data.orbital_l.push_back(l);
        data.orbital_m.push_back(m);
        data.orbital_alphas.push_back(alpha);

        double n_float = static_cast<double>(n);
        double log_norm = 0.5 * ((2.0 * n_float + 1.0) * std::log(2.0 * alpha) - log_gamma(2.0 * n_float + 1.0));
        data.orbital_norms.push_back(std::exp(log_norm));
    }

    return data;
}

} // namespace sto_core

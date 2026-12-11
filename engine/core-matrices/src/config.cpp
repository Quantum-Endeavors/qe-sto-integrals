#include "sto_core/config.hpp"

#include <nlohmann/json.hpp>

namespace sto_core {

CoreMatrixOptions CoreMatrixOptions::from_plan(const nlohmann::json& plan) {
    CoreMatrixOptions options;
    if (!plan.contains("options") || plan.at("options").is_null()) {
        return options;
    }
    const auto& raw = plan.at("options");

    auto read_int = [&](const char* key, int& target) {
        if (raw.contains(key)) target = raw.at(key).get<int>();
    };
    auto read_double = [&](const char* key, double& target) {
        if (raw.contains(key)) target = raw.at(key).get<double>();
    };
    auto read_bool = [&](const char* key, bool& target) {
        if (raw.contains(key)) target = raw.at(key).get<bool>();
    };

    read_int("radial_panels", options.radial_panels);
    read_int("radial_order", options.radial_order);
    read_int("angular_n_u", options.angular_n_u);
    read_int("angular_n_phi", options.angular_n_phi);
    read_double("tail_exponent", options.tail_exponent);
    read_int("becke_iterations", options.becke_iterations);
    read_int("point_batch_size", options.point_batch_size);
    read_double("max_work_mb", options.max_work_mb);
    read_bool("overwrite", options.overwrite);
    read_bool("check_finite", options.check_finite);

    return options;
}

} // namespace sto_core

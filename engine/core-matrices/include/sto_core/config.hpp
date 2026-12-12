#pragma once

#include <nlohmann/json_fwd.hpp>

namespace sto_core {

// Grid options, read from the plan's "options" object. Defaults were calibrated by a
// grid-convergence sweep (README "Accuracy").
struct CoreMatrixOptions {
    int radial_panels = 64;  // 16 under-resolves V for a tight 1s next to diffuse functions
    int radial_order = 22;
    // 48 x 96 since 2026-10 (was 24 x 48): see README "Accuracy".
    int angular_n_u = 48;
    int angular_n_phi = 96;
    double tail_exponent = 30.0;
    int becke_iterations = 3;
    int point_batch_size = 0; // <= 0 selects an automatic value
    double max_work_mb = 512.0;
    bool overwrite = false;
    bool check_finite = true;

    static CoreMatrixOptions from_plan(const nlohmann::json& plan);
};

} // namespace sto_core

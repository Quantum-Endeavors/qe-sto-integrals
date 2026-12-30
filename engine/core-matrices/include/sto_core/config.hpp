#pragma once

#include <nlohmann/json_fwd.hpp>

namespace sto_core {

// Grid options, read from the plan's "options" object. Defaults were calibrated by a
// grid-convergence sweep (README "Accuracy").
struct CoreMatrixOptions {
    int radial_order = 14;          // Gauss-Legendre nodes per radial panel
    double panel_width = 0.9;       // bohr, the widest radial panel inside the molecule
    int angular_points = 3470;      // of the Lebedev rule on every radial shell
    double tail_exponent = 30.0;    // the grid ends where exp(-(smallest exponent) r) is exp(-30)
    double point_tolerance = 1e-15; // points that change no matrix entry by more than this are skipped
    int point_batch_size = 0; // <= 0 selects an automatic value
    double max_work_mb = 512.0;
    bool overwrite = false;
    bool check_finite = true;
    bool x2c = false; // also compute W, the nuclear attraction between orbital gradients

    static CoreMatrixOptions from_plan(const nlohmann::json& plan);
};

} // namespace sto_core

// sto-build-core-matrices: S, T, V_ne, H_core and the dipole integrals of one plan, on the GPU.
//
//   sto-build-core-matrices <plan.json> <output.h5>
//
// With "x2c": true in the plan's options it adds W = <grad mu|V_ne|grad nu>.
//
// Exit status: 0 success, 2 usage, 3 no CUDA device, 1 any other failure.

#include <chrono>
#include <cstdio>
#include <exception>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>

#include "sto_core/gpu_builder.hpp"
#include "sto_core/hdf5_writer.hpp"
#include "sto_core/plan.hpp"

namespace {

void usage(const char* argv0) {
    std::fprintf(stderr,
                 "usage: %s <plan.json> <output.h5>\n"
                 "  Builds S, T, V_ne, H_core and the dipole integrals <mu|x_k|nu> on the GPU,\n"
                 "  and with the plan option \"x2c\" also W = <grad mu|V_ne|grad nu>.\n",
                 argv0);
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        usage(argv[0]);
        return 0;
    }
    if (argc != 3) {
        usage(argv[0]);
        return 2;
    }
    try {
        std::ifstream in(argv[1]);
        if (!in) {
            std::fprintf(stderr, "cannot open %s\n", argv[1]);
            return 1;
        }
        nlohmann::json plan;
        in >> plan;
        auto options = sto_core::CoreMatrixOptions::from_plan(plan);
        auto data = sto_core::parse_plan(plan, options);

        if (!sto_core::cuda_available()) {
            std::fprintf(stderr, "no CUDA device is available\n");
            return 3;
        }
        auto t0 = std::chrono::steady_clock::now();
        sto_core::CoreMatrices matrices = sto_core::build_core_matrices_cuda(data, options);
        double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        sto_core::write_hdf5(argv[2], matrices, data);
        std::printf("backend=cuda n_atoms=%d N=%d wall_time=%.3fs\n", data.n_centers(), matrices.n, seconds);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "sto-build-core-matrices failed: %s\n", e.what());
        return 1;
    }
}

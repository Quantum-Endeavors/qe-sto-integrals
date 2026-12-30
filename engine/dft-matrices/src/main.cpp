/*
 * sto-dft-matrices: the two-electron part of the Kohn-Sham matrix for one density.
 * docs/kohn-sham-matrices.md describes the files; `--help` the options.
 */

#include "sto_dft/files.hpp"
#include "sto_dft/host_threads.hpp"
#include "sto_dft/matrix_builder.hpp"
#include "sto_dft/serve.hpp"
#include "sto_dft/spin_density.hpp"
#include "sto_dft/starting_density.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

    constexpr const char* kUsage = R"(usage:
  sto-dft-matrices RESULT.h5 --starting-density -o OUT.h5
  sto-dft-matrices RESULT.h5 --functional NAME --density D.h5 -o OUT.h5 [options]
  sto-dft-matrices --serve [--gpu-memory-gb X] [--backend cuda|host]

RESULT.h5 is a result file of `qe-sto-integrals run` (with --long-range 0.3 for wb97m-v); D.h5 holds
the symmetric N x N density matrix 2 C C^T as /density, or for open shells the 2 x N x N matrices
C C^T of the alpha and the beta electrons; the results then are 2 x N x N too.

  --functional NAME     pbe, pbe0, b3lyp, r2scan or wb97m-v
  --grid NAME           coarse, small, medium (default), heavy, fine or ultrafine
  --parts               also write J, K, K_long and V_xc
  --grid-check          also print how far the grid's S and T are from the exact ones
  --eri-memory-gb X     device memory for the integrals (default: what is free)
  --backend cuda|host   host is a slow reference implementation

--serve keeps running and keeps everything on the GPU between matrices, for any number of molecules. It reads
one JSON request per line and answers each with one line (docs/kohn-sham-matrices.md, "Long-running mode").
  --gpu-memory-gb X     device memory for all molecules together (default: what is free)
)";

    class Usage : public std::runtime_error {
        using std::runtime_error::runtime_error;
    };

    struct Arguments {
        std::string result, density, output, functional, grid = "medium";
        bool        serve = false, starting = false, parts = false, grid_check = false;
        usize       device_bytes = 0;
        sto_dft::BuilderOptions builder;
    };

    Arguments parse(int argc, char** argv) {
        Arguments  a;
        const auto bytes = [](const std::string& flag, const std::string& text) {
            f64 gb = 0.0;
            try {
                gb = std::stod(text);
            } catch (const std::exception&) { }
            if (!(gb > 0.0)) throw Usage(flag + " needs a positive number");
            return static_cast<usize>(gb * 1e9);
        };
        for (int i = 1; i < argc; ++i) {
            const std::string flag = argv[i];
            const auto        next = [&]() -> std::string {
                if (++i >= argc) throw Usage(flag + " needs a value");
                return argv[i];
            };
            if (flag == "--functional") a.functional = next();
            else if (flag == "--density") a.density = next();
            else if (flag == "--grid") a.grid = next();
            else if (flag == "-o") a.output = next();
            else if (flag == "--starting-density") a.starting = true;
            else if (flag == "--parts") a.parts = true;
            else if (flag == "--grid-check") a.grid_check = true;
            else if (flag == "--serve") a.serve = true;
            else if (flag == "--eri-memory-gb") a.builder.eri_bytes = bytes(flag, next());
            else if (flag == "--gpu-memory-gb") a.device_bytes = bytes(flag, next());
            else if (flag == "--backend") {
                const std::string name = next();
                if (name != "cuda" && name != "host") throw Usage("--backend is cuda or host");
                a.builder.backend = name == "host" ? sto_dft::Backend::host : sto_dft::Backend::cuda;
            } else if (!flag.starts_with("-") && a.result.empty()) a.result = flag;
            else throw Usage("unexpected argument '" + flag + "'");
        }
        if (a.serve) {
            if (!a.result.empty() || !a.output.empty() || !a.functional.empty() || !a.density.empty() || a.starting || a.parts
                || a.grid_check || a.builder.eri_bytes != 0)
                throw Usage("--serve takes only --gpu-memory-gb and --backend; the rest comes with the requests");
            return a;
        }
        if (a.device_bytes != 0) throw Usage("--gpu-memory-gb belongs to --serve");
        if (a.result.empty() || a.output.empty()) throw Usage("a result file and -o are needed");
        if (a.starting != a.functional.empty() || a.starting != a.density.empty())
            throw Usage("give either --starting-density, or --functional and --density");
        return a;
    }

    f64 seconds_since(std::chrono::steady_clock::time_point start) {
        return std::chrono::duration<f64>(std::chrono::steady_clock::now() - start).count();
    }

    int run(const Arguments& args) {
        using namespace sto_dft;
        if (args.serve) return serve({.backend = args.builder.backend, .device_bytes = args.device_bytes}, std::cin, std::cout);
        const InputFile file{args.result};
        const Molecule  molecule = file.molecule();
        MatrixInput     input;
        input.molecule = molecule;
        input.basis    = file.slater_basis();
        const usize n = static_cast<usize>(input.basis.size());

        if (args.starting) {
            const vec<f64> density = starting_density(molecule, input.basis, file.doubles("S"), file.doubles("T"), file.speed_of_light());
            OutputFile     out{args.output};
            out.matrix("density", n, n, density);
            out.finish();
            std::printf("{\"n_basis_functions\": %zu}\n", n);
            return 0;
        }

        auto             start = std::chrono::steady_clock::now();
        const Functional functional{args.functional};
        const auto       becke = args.builder.backend == Backend::host ? BeckeEvaluator{becke_weights_host} :
#ifdef STO_DFT_HAVE_CUDA
                                                                 BeckeEvaluator{becke_weights_cuda};
#else
                                                                 throw std::invalid_argument("this build has no CUDA support");
#endif
        const GridShape shape = grid_preset(args.grid);
        input.grid            = build_grid(molecule, shape, becke);
        if (functional.has_vv10()) input.nonlocal_grid = build_grid(molecule, nonlocal_shape(shape), becke);
        if (file.has("eri")) input.eri = file.eri("eri", n);
        if (functional.long_range_exchange() != 0.0) {
            if (!file.has("eri_lr"))
                throw std::invalid_argument(args.functional + " needs the long-range integrals: run qe-sto-integrals with --long-range "
                                            + std::to_string(functional.omega()));
            const f64 omega = file.attribute("eri_lr", "omega");
            if (std::abs(omega - functional.omega()) > 1e-12)
                throw std::invalid_argument("the long-range integrals are for omega = " + std::to_string(omega) + ", "
                                            + args.functional + " needs " + std::to_string(functional.omega()));
            input.eri_long = file.eri("eri_lr", n);
        }
        const vec<f64> density = InputFile{args.density}.doubles("density");
        const int      spins  = static_cast<int>(spin_count(density, n));
        const usize    points = input.grid.size(), nonlocal_points = input.nonlocal_grid.size();
        const u64      integrals = (input.eri.functions != 0 ? input.eri.size() : 0) + (input.eri_long.functions != 0 ? input.eri_long.size() : 0);
        MatrixBuilder  builder(std::move(input), args.functional, args.builder, spins);
        const f64      setup = seconds_since(start);

        start                 = std::chrono::steady_clock::now();
        const Potential v     = builder.build(density, args.parts);
        const f64       build = seconds_since(start);

        nlohmann::json report          = write_potential(args.output, v, args.functional, args.grid);
        report["n_basis_functions"]    = n;
        report["grid_points"]          = points;
        report["nonlocal_grid_points"] = nonlocal_points;
        report["integrals_on_device"]  = integrals != 0 ? static_cast<f64>(builder.resident_integrals()) / static_cast<f64>(integrals) : 1.0;
        report["setup_seconds"]        = setup;
        report["build_seconds"]        = build;
        if (args.grid_check) {
            const auto error             = builder.grid_error(file.doubles("S"), file.doubles("T"));
            report["grid_overlap_error"] = error.overlap;
            report["grid_kinetic_error"] = error.kinetic;
        }
        std::puts(report.dump().c_str());
        return 0;
    }

} // namespace

int main(int argc, char** argv) {
    sto_dft::limit_host_threads();
    if (argc == 2 && (std::string{argv[1]} == "--help" || std::string{argv[1]} == "-h")) {
        std::fputs(kUsage, stdout);
        return 0;
    }
    try {
        return run(parse(argc, argv));
    } catch (const Usage& e) {
        std::fprintf(stderr, "sto-dft-matrices: %s\n\n%s", e.what(), kUsage);
        return 2;
    } catch (const std::invalid_argument& e) {
        std::fprintf(stderr, "sto-dft-matrices: %s\n", e.what());
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "sto-dft-matrices: %s\n", e.what());
        return 1;
    }
}

/*
 * moments_check <plan.json> [--tolerance T] [--omega W]
 *
 * Builds the contraction plan of the plan's in-memory cache and compares the
 * device Filon moment table against fourier_sto::build_moment_table for the
 * same distances (relative to the table's largest magnitude; agreement is to
 * rounding). --omega W checks the long-range operator's table on its own band. No reference cache needed. Exit status 0 within the tolerance.
 */

#include "ft_eri/cache_assembly.hpp"
#include "ft_eri/moments.hpp"
#include "ft_eri/plan.hpp"
#include "fourier_sto/contraction_plan.hpp"
#include "fourier_sto/filon.hpp"
#include "fourier_sto/threads.hpp"

#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            std::cerr << "usage: moments_check <plan.json> [--tolerance T] [--omega W]\n";
            return 2;
        }
        double tolerance = 1e-13;
        double omega     = 0.0;
        for (int i = 2; i < argc; ++i) {
            if (std::strcmp(argv[i], "--tolerance") == 0 && i + 1 < argc) {
                tolerance = std::stod(argv[++i]);
            } else if (std::strcmp(argv[i], "--omega") == 0 && i + 1 < argc) {
                omega = std::stod(argv[++i]);
            }
        }
        using Clock = std::chrono::steady_clock;
        std::string            warning;
        const ft_eri::PlanData plan      = ft_eri::load_plan(argv[1], &warning);
        const auto             assembled = ft_eri::assemble_cache(plan);
        const auto             cplan     = fourier_sto::build_contraction_plan(*assembled.cache);
        const usize            lambda_max = 2 * static_cast<usize>(assembled.canonical.lmax);

        const auto grid = omega > 0.0 ? fourier_sto::FilonGrid::make(12.0 * omega, 5.0 * omega, 48, omega) : assembled.grid;

        const auto host_start = Clock::now();
        const auto host       = fourier_sto::build_moment_table(grid, cplan.distances.values, lambda_max, 0);
        const double host_ms  = std::chrono::duration<double, std::milli>(Clock::now() - host_start).count();

        ft_eri::MomentReport report;
        const auto           device_start = Clock::now();
        const auto           device       = ft_eri::device_moment_table(grid, cplan.distances.values, lambda_max, &report);
        const double         device_total_ms = std::chrono::duration<double, std::milli>(Clock::now() - device_start).count();
        std::vector<double>  ours(device.size());
        device.copy_to_host(ours);

        double scale = 0.0, worst = 0.0;
        size_t worst_index = 0;
        for (size_t i = 0; i < host.size(); ++i) {
            scale = std::max(scale, std::abs(host[i]));
            const double dev = std::abs(ours[i] - host[i]);
            if (dev > worst) {
                worst       = dev;
                worst_index = i;
            }
        }
        const double relative = scale > 0.0 ? worst / scale : worst;
        std::cout << "distances: " << cplan.distances.size() << ", quadrature points " << report.total_points << " (max "
                  << report.max_points << " per distance), table " << report.table_bytes / (1 << 20) << " MiB\n"
                  << "host     : " << host_ms << " ms (" << fourier_sto::effective_hardware_threads() << " threads)\n"
                  << "device   : " << device_total_ms << " ms (prepare " << report.prepare_ms << ", device " << report.device_ms
                  << "), scratch " << report.scratch_bytes / (1 << 20) << " MiB\n"
                  << "compare  : max |W_dev - W_host| = " << worst << " at " << worst_index << " (host " << host[worst_index]
                  << "), table max |W| = " << scale << ", relative " << relative << '\n';
        const bool pass = relative <= tolerance;
        std::cout << (pass ? "PASS" : "FAIL") << " (tolerance " << tolerance << ")\n";
        return pass ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "moments_check: " << error.what() << '\n';
        return 1;
    }
}

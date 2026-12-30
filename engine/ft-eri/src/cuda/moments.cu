#include "ft_eri/moments.hpp"

#include "cudax/check.cuh"
#include "cudax/stream.cuh"
#include "fourier_sto/threads.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace ft_eri {

    namespace {

        using Clock = std::chrono::steady_clock;

        [[nodiscard]] double since_ms(Clock::time_point start) {
            return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        }

        void check_cublas(cublasStatus_t status, const char* expression) {
            if (status != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error(std::string{"cuBLAS error "} + cublasGetStatusName(status) + " from "
                                         + expression);
            }
        }
#define FT_CUBLAS_CHECK(expression) check_cublas((expression), #expression)

        constexpr int    kThreads        = 256;
        constexpr int    kMaxOrders      = 104; // lambda_max + 1 bound of the per-thread Bessel array (lmax <= 51)
        constexpr double kSeriesThreshold = 0.5;
        constexpr int    kForwardMargin  = 12;
        constexpr int    kDownwardMargin = 64;
        constexpr double kRescaleLimit   = 1e250;
        constexpr usize  kPanelOrder     = fourier_sto::kMomentPanelOrder; // 16
        constexpr usize  kMinPanels      = 48;

        /** coupling_tables.cpp's spherical_bessel: series / forward / downward regimes, same thresholds. */
        __device__ void spherical_bessel(int n_max, double x, double* out) {
            if (x == 0.0) {
                out[0] = 1.0;
                for (int n = 1; n <= n_max; ++n) out[n] = 0.0;
                return;
            }
            if (x < kSeriesThreshold) {
                const double half_x_squared = 0.5 * x * x;
                for (int n = 0; n <= n_max; ++n) {
                    double term = 1.0;
                    for (int factor = 1; factor <= n; ++factor) term *= x / static_cast<double>(2 * factor + 1);
                    double sum = term;
                    for (int t = 1; t <= 24; ++t) {
                        term *= -half_x_squared / (static_cast<double>(t) * static_cast<double>(2 * (n + t) + 1));
                        sum += term;
                        if (fabs(term) <= fabs(sum) * 1e-18) break;
                    }
                    out[n] = sum;
                }
                return;
            }
            const double sin_x = sin(x);
            const double cos_x = cos(x);
            if (x > static_cast<double>(n_max + kForwardMargin)) {
                out[0] = sin_x / x;
                if (n_max == 0) return;
                out[1] = sin_x / (x * x) - cos_x / x;
                for (int n = 1; n + 1 <= n_max; ++n) {
                    out[n + 1] = static_cast<double>(2 * n + 1) / x * out[n] - out[n - 1];
                }
                return;
            }
            if (n_max == 0) {
                out[0] = sin_x / x;
                return;
            }
            const int start = n_max + kDownwardMargin;
            double    above = 0.0;
            double    here  = 1e-30;
            for (int n = start; n-- > 0;) {
                const double below = static_cast<double>(2 * n + 3) / x * here - above;
                above              = here;
                here               = below;
                if (n + 1 <= n_max) out[n + 1] = above;
                if (fabs(here) > kRescaleLimit) {
                    here *= 1.0 / kRescaleLimit;
                    above *= 1.0 / kRescaleLimit;
                    for (int stored = n + 1; stored <= n_max; ++stored) out[stored] *= 1.0 / kRescaleLimit;
                }
            }
            out[0]               = here;
            const double exact_0 = sin_x / x;
            const double exact_1 = sin_x / (x * x) - cos_x / x;
            const double scale   = fabs(exact_0) >= fabs(exact_1) ? exact_0 / out[0] : exact_1 / out[1];
            for (int n = 0; n <= n_max; ++n) out[n] *= scale;
        }

        /**
         * Quadrature tiles of one distance: for point p (panel-major, 16 Gauss-
         * Legendre points per panel on phi in [0, pi]) the Chebyshev row
         * cheb[p][n] = T_n(cos phi_p), n < N, and the Bessel-weighted kernel
         * kernel[p][lambda] = w_p |dk/dphi|_p j_lambda(k_p D), times exp(-k_p^2 / (4 omega^2))
         * for the long-range operator (omega > 0). One thread per point.
         */
        __global__ void moment_tiles_kernel(double distance, int n_panels, const double* __restrict__ base_x,
                                            const double* __restrict__ base_w, double scale, double theta_max, int n_nodes,
                                            int n_orders, double omega, double* __restrict__ cheb,
                                            double* __restrict__ kernel) {
            const int point    = blockIdx.x * blockDim.x + threadIdx.x;
            const int n_points = n_panels * static_cast<int>(kPanelOrder);
            if (point >= n_points) return;
            const int    panel  = point / static_cast<int>(kPanelOrder);
            const int    j      = point % static_cast<int>(kPanelOrder);
            const double width  = 3.141592653589793238462643383279502884 / static_cast<double>(n_panels);
            const double left   = static_cast<double>(panel) * width;
            const double mid    = left + 0.5 * width;
            const double phi    = mid + 0.5 * width * base_x[j];
            const double weight = 0.5 * width * base_w[j];
            // filon.cpp's jacobian_and_k
            const double theta    = theta_max * (1.0 + cos(phi)) / 2.0;
            const double c        = cos(theta);
            const double sec2     = 1.0 / (c * c);
            const double k        = scale * tan(theta);
            const double jacobian = scale * sec2 * (theta_max / 2.0) * sin(phi);
            double       factor   = weight * jacobian;
            if (omega > 0.0) { // FilonGrid::operator_factor: erf(omega r)/r instead of 1/r
                const double q = k / (2.0 * omega);
                factor *= exp(-q * q);
            }

            double bessel[kMaxOrders];
            spherical_bessel(n_orders - 1, k * distance, bessel);
            double* kernel_row = kernel + static_cast<size_t>(point) * n_orders;
            for (int lambda = 0; lambda < n_orders; ++lambda) kernel_row[lambda] = factor * bessel[lambda];

            const double x      = cos(phi);
            double*      t_row  = cheb + static_cast<size_t>(point) * n_nodes;
            double       t_prev = 1.0;
            double       t_cur  = x;
            for (int order = 0; order < n_nodes; ++order) {
                t_row[order] = order == 0 ? 1.0 : (order == 1 ? x : t_cur);
                if (order >= 1) {
                    const double next = 2.0 * x * t_cur - t_prev;
                    t_prev            = t_cur;
                    t_cur             = next;
                }
            }
        }

        /** filon.cpp's max_dk_dphi: the largest |dk/dphi| on a 20001-point scan of [0, pi]. */
        [[nodiscard]] double max_dk_dphi(const fourier_sto::FilonGrid& grid) {
            const double theta_max = grid.theta_max();
            double       best      = 0.0;
            for (usize i = 0; i <= 20000; ++i) {
                const double phi   = std::numbers::pi * static_cast<double>(i) / 20000.0;
                const double theta = theta_max * (1.0 + std::cos(phi)) / 2.0;
                const double c     = std::cos(theta);
                const double jac   = grid.scale * (1.0 / (c * c)) * (theta_max / 2.0) * std::sin(phi);
                best               = std::max(best, jac);
            }
            return best;
        }

        /** filon.cpp's default_moment_panels with the scan hoisted out of the per-distance call. */
        [[nodiscard]] usize panels_for(const fourier_sto::FilonGrid& grid, double distance, double jacobian_max) {
            const usize poly = std::max<usize>(
                kMinPanels, static_cast<usize>(std::ceil(static_cast<double>(grid.n_nodes) * std::numbers::pi / 5.0)));
            if (distance <= 0.0) return poly;
            const usize phase = static_cast<usize>(std::ceil(2.0 * distance * jacobian_max));
            return std::max(poly, phase);
        }

    } // namespace

    cudax::DeviceBuf<f64> device_moment_table(const fourier_sto::FilonGrid& grid, std::span<const f64> distances,
                                              usize lambda_max, MomentReport* report) {
        const auto  prepare_start = Clock::now();
        const usize n_nodes       = grid.n_nodes;
        const usize n_orders      = lambda_max + 1;
        if (n_orders > static_cast<usize>(kMaxOrders)) {
            throw std::runtime_error("device moment table supports lambda_max < " + std::to_string(kMaxOrders));
        }
        for (const f64 distance : distances) {
            if (!(distance > 0.0)) {
                throw std::invalid_argument("device moment table: every distance must be positive (D = 0 is the "
                                            "contraction's own zero-displacement path)");
            }
        }

        // Panel counts (host, cheap) and the synthesis matrix G[n][i] = f_n T_n(x_i),
        // f_0 = 1/N, f_n = 2/N: W = G^T mu, i.e. column-major W(n_orders x N_i) =
        // mu(n_orders x N_n) G(N_n x N_i) with G row-major [n][i] == column-major (N_i x N_n)^T.
        const double       jacobian_max = max_dk_dphi(grid);
        std::vector<usize> panels(distances.size());
        usize              max_points = 0, total_points = 0;
        for (usize d = 0; d < distances.size(); ++d) {
            panels[d]          = panels_for(grid, distances[d], jacobian_max);
            const usize points = panels[d] * kPanelOrder;
            max_points         = std::max(max_points, points);
            total_points += points;
        }
        std::vector<double> synthesis(n_nodes * n_nodes); // row-major [n][i]
        {
            const std::vector<double> cheb = fourier_sto::chebyshev_matrix(grid); // [n][i]
            for (usize order = 0; order < n_nodes; ++order) {
                const double factor = (order == 0 ? 1.0 : 2.0) / static_cast<double>(n_nodes);
                for (usize i = 0; i < n_nodes; ++i) {
                    synthesis[order * n_nodes + i] = factor * cheb[order * n_nodes + i];
                }
            }
        }
        std::vector<double> base_x(kPanelOrder), base_w(kPanelOrder);
        fourier_sto::gauss_legendre(kPanelOrder, base_x, base_w);

        cudax::DeviceBuf<double> base_x_dev(kPanelOrder), base_w_dev(kPanelOrder), synthesis_dev(synthesis.size());
        base_x_dev.copy_from_host(std::span<const double>{base_x});
        base_w_dev.copy_from_host(std::span<const double>{base_w});
        synthesis_dev.copy_from_host(std::span<const double>{synthesis});
        cudax::DeviceBuf<double> cheb(max_points * n_nodes);
        cudax::DeviceBuf<double> kernel(max_points * n_orders);
        cudax::DeviceBuf<double> moments(n_nodes * n_orders); // row-major [n][lambda]
        cudax::DeviceBuf<f64>    table(distances.size() * n_nodes * n_orders);

        cudax::Stream  stream;
        cublasHandle_t blas = nullptr;
        FT_CUBLAS_CHECK(cublasCreate(&blas));
        FT_CUBLAS_CHECK(cublasSetStream(blas, stream.get()));
        FT_CUBLAS_CHECK(cublasSetPointerMode(blas, CUBLAS_POINTER_MODE_HOST));
        const double prepare_ms = since_ms(prepare_start);

        const auto   device_start = Clock::now();
        const double one = 1.0, zero = 0.0;
        const int    m_orders = static_cast<int>(n_orders);
        const int    nn       = static_cast<int>(n_nodes);
        try {
            for (usize d = 0; d < distances.size(); ++d) {
                const int n_points = static_cast<int>(panels[d] * kPanelOrder);
                moment_tiles_kernel<<<static_cast<unsigned>((n_points + kThreads - 1) / kThreads), kThreads, 0, stream.get()>>>(
                    distances[d], static_cast<int>(panels[d]), base_x_dev.data(), base_w_dev.data(), grid.scale,
                    grid.theta_max(), nn, m_orders, grid.omega, cheb.data(), kernel.data());
                CUDAX_CHECK(cudaGetLastError());
                // mu (column-major n_orders x N) = kernel (n_orders x points, lda n_orders) cheb^T (cheb column-major N x points, ldb N)
                FT_CUBLAS_CHECK(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, m_orders, nn, n_points, &one, kernel.data(),
                                            m_orders, cheb.data(), nn, &zero, moments.data(), m_orders));
                // W (column-major n_orders x N_i) = mu (n_orders x N_n) G^T (G row-major [n][i] is column-major N_i x N_n)
                FT_CUBLAS_CHECK(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, m_orders, nn, nn, &one, moments.data(),
                                            m_orders, synthesis_dev.data(), nn, &zero,
                                            table.data() + d * n_nodes * n_orders, m_orders));
            }
            CUDAX_CHECK(cudaStreamSynchronize(stream.get()));
        } catch (...) {
            (void)cublasDestroy(blas);
            throw;
        }
        (void)cublasDestroy(blas);
        const double device_ms = since_ms(device_start);

        if (report != nullptr) {
            report->prepare_ms    = prepare_ms;
            report->device_ms     = device_ms;
            report->n_distances   = distances.size();
            report->total_points  = total_points;
            report->max_points    = max_points;
            report->scratch_bytes = cheb.size_bytes() + kernel.size_bytes() + moments.size_bytes() + synthesis_dev.size_bytes();
            report->table_bytes   = table.size_bytes();
        }
        return table;
    }

    cudax::DeviceBuf<f64> device_moment_table_with_tail(const fourier_sto::FilonGrid& grid, std::span<const f64> distances,
                                                        usize lambda_max, const TailRule& rule,
                                                        const TailMomentOptions& tail_options, usize threads,
                                                        MomentReport* report, TailMomentReport* tail_report) {
        const auto                host_start = Clock::now();
        const std::vector<double> tail_host  = tail_weight_table(rule, distances, static_cast<int>(lambda_max), threads, tail_options);
        const double              host_ms    = since_ms(host_start);
        cudax::DeviceBuf<f64> merged = device_moment_table_with_tail_rows(grid, distances, lambda_max, tail_host,
                                                                          static_cast<usize>(rule.n_nodes), report, tail_report);
        if (tail_report != nullptr) {
            tail_report->host_ms = host_ms;
            tail_report->threads = threads == 0 ? fourier_sto::effective_hardware_threads() : threads;
        }
        return merged;
    }

    cudax::DeviceBuf<f64> device_moment_table_with_tail_rows(const fourier_sto::FilonGrid& grid, std::span<const f64> distances,
                                                             usize lambda_max, std::span<const f64> tail_host, usize n_tail,
                                                             MomentReport* report, TailMomentReport* tail_report) {
        const usize n_low    = grid.n_nodes;
        const usize n_orders = lambda_max + 1;
        const usize n_total  = n_low + n_tail;
        if (tail_host.size() != distances.size() * n_tail * n_orders) {
            throw std::invalid_argument("tail weight table has the wrong size for these distances");
        }

        cudax::DeviceBuf<f64> low = device_moment_table(grid, distances, lambda_max, report);

        const auto            merge_start = Clock::now();
        cudax::DeviceBuf<f64> merged(distances.size() * n_total * n_orders);
        if (!distances.empty()) {
            CUDAX_CHECK(cudaMemcpy2D(merged.data(), n_total * n_orders * sizeof(f64), low.data(), n_low * n_orders * sizeof(f64),
                                     n_low * n_orders * sizeof(f64), distances.size(), cudaMemcpyDeviceToDevice));
            CUDAX_CHECK(cudaMemcpy2D(merged.data() + n_low * n_orders, n_total * n_orders * sizeof(f64), tail_host.data(),
                                     n_tail * n_orders * sizeof(f64), n_tail * n_orders * sizeof(f64), distances.size(),
                                     cudaMemcpyHostToDevice));
            CUDAX_CHECK(cudaDeviceSynchronize());
        }
        if (tail_report != nullptr) {
            tail_report->merge_ms    = since_ms(merge_start);
            tail_report->n_distances = distances.size();
            tail_report->table_bytes = tail_host.size() * sizeof(f64);
        }
        return merged;
    }

    std::vector<f64> extended_zero_weights(const fourier_sto::FilonGrid& grid, const TailRule* rule) {
        std::vector<f64> weights = fourier_sto::zero_displacement_weights(grid);
        if (rule != nullptr) {
            weights.insert(weights.end(), rule->g.begin(), rule->g.end());
        }
        return weights;
    }

} // namespace ft_eri

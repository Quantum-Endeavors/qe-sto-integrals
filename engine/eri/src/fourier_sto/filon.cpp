#include "fourier_sto/filon.hpp"

#include "fourier_sto/coupling_tables.hpp"
#include "fourier_sto/threads.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <mutex>
#include <thread>
#include <vector>

#ifdef ERI_HAVE_BLAS
extern "C" void dgemm_(const char* transa, const char* transb, const int* m, const int* n,
                       const int* k, const double* alpha, const double* a, const int* lda,
                       const double* b, const int* ldb, const double* beta, double* c,
                       const int* ldc);
#endif

namespace fourier_sto {

    namespace {

        constexpr usize kMinPanels = 48;

        struct PhiQuadrature {
            vec<f64> phi;
            vec<f64> weight;
        };

        [[nodiscard]] PhiQuadrature phi_quadrature(usize n_panels, usize order) {
            vec<f64> base_x(order);
            vec<f64> base_w(order);
            gauss_legendre(order, base_x, base_w);
            PhiQuadrature q;
            q.phi.reserve(n_panels * order);
            q.weight.reserve(n_panels * order);
            const f64 width = std::numbers::pi / static_cast<f64>(n_panels);
            for (usize panel = 0; panel < n_panels; ++panel) {
                const f64 left = static_cast<f64>(panel) * width;
                const f64 mid  = left + 0.5 * width;
                for (usize j = 0; j < order; ++j) {
                    q.phi.push_back(mid + 0.5 * width * base_x[j]);
                    q.weight.push_back(0.5 * width * base_w[j]);
                }
            }
            return q;
        }

        /** k(phi) and |dk/dphi| on phi in [0, pi]. */
        inline void jacobian_and_k(const FilonGrid& grid, f64 phi, f64& k, f64& jacobian) {
            const f64 theta = grid.theta_max() * (1.0 + std::cos(phi)) / 2.0;
            const f64 c     = std::cos(theta);
            const f64 sec2  = 1.0 / (c * c);
            k               = grid.scale * std::tan(theta);
            jacobian        = grid.scale * sec2 * (grid.theta_max() / 2.0) * std::sin(phi);
        }

        [[nodiscard]] f64 max_dk_dphi(const FilonGrid& grid) {
            f64 best = 0.0;
            for (usize i = 0; i <= 20000; ++i) {
                const f64 phi = std::numbers::pi * static_cast<f64>(i) / 20000.0;
                f64 k = 0.0, jac = 0.0;
                jacobian_and_k(grid, phi, k, jac);
                best = std::max(best, jac);
            }
            return best;
        }

        /**
         * mu[n][lambda] = int cos(n phi) j_lambda(k D) |dk/dphi| dphi with
         * cos(n phi) by the Chebyshev recurrence in n (x = cos phi).
         */
        [[nodiscard]] vec<f64> chebyshev_moments(const FilonGrid& grid, f64 distance,
                                                 usize lambda_max, usize n_panels) {
            const usize n_orders = lambda_max + 1;
            const usize n        = grid.n_nodes;
            vec<f64>    moments(n * n_orders, 0.0);
            const PhiQuadrature q = phi_quadrature(n_panels, kMomentPanelOrder);
            vec<f64> bessel(n_orders);
#ifdef ERI_HAVE_BLAS
            // The double sum over quadrature points is a GEMM: moments[n][lambda]
            // = sum_p T_n(x_p) * (w_p jac_p j_lambda(k_p D)). Points are processed
            // in chunks so the two operand tiles stay small; each chunk is one
            // dgemm accumulating into `moments` (row-major [n][n_orders] is the
            // column-major n_orders x n product B^T T^T).
            constexpr usize kChunk = 2048;
            vec<f64> cheb(kChunk * n);          // row-major [point][order]  == column-major [order][point]
            vec<f64> kernel(kChunk * n_orders); // row-major [point][lambda] == column-major [lambda][point]
            for (usize begin = 0; begin < q.phi.size(); begin += kChunk) {
                const usize count = std::min(kChunk, q.phi.size() - begin);
                for (usize local = 0; local < count; ++local) {
                    const usize point = begin + local;
                    f64 k = 0.0, jac = 0.0;
                    jacobian_and_k(grid, q.phi[point], k, jac);
                    spherical_bessel(lambda_max, k * distance, bessel);
                    const f64 scale = q.weight[point] * jac * grid.operator_factor(k);
                    f64* kernel_row = kernel.data() + local * n_orders;
                    for (usize lambda = 0; lambda < n_orders; ++lambda) {
                        kernel_row[lambda] = scale * bessel[lambda];
                    }
                    const f64 x      = std::cos(q.phi[point]);
                    f64*      t_row  = cheb.data() + local * n;
                    f64       t_prev = 1.0;
                    f64       t_cur  = x;
                    for (usize order = 0; order < n; ++order) {
                        t_row[order] = order == 0 ? 1.0 : (order == 1 ? x : t_cur);
                        if (order >= 1) {
                            const f64 next = 2.0 * x * t_cur - t_prev;
                            t_prev         = t_cur;
                            t_cur          = next;
                        }
                    }
                }
                // C[lambda][order] (column-major n_orders x n) = kernel (n_orders x count, lda n_orders)
                // times cheb^T, where cheb is column-major n x count (ldb n).
                const char no_trans = 'N';
                const char trans    = 'T';
                const int  m        = static_cast<int>(n_orders);
                const int  nn       = static_cast<int>(n);
                const int  kk       = static_cast<int>(count);
                const f64  alpha    = 1.0;
                const f64  beta     = 1.0;
                dgemm_(&no_trans, &trans, &m, &nn, &kk, &alpha, kernel.data(), &m, cheb.data(), &nn, &beta,
                       moments.data(), &m);
            }
#else
            for (usize point = 0; point < q.phi.size(); ++point) {
                f64 k = 0.0, jac = 0.0;
                jacobian_and_k(grid, q.phi[point], k, jac);
                spherical_bessel(lambda_max, k * distance, bessel);
                const f64 scale = q.weight[point] * jac * grid.operator_factor(k);
                const f64 x     = std::cos(q.phi[point]);
                f64       t_prev = 1.0;
                f64       t_cur  = x;
                for (usize order = 0; order < n; ++order) {
                    const f64 t = order == 0 ? 1.0 : (order == 1 ? x : t_cur);
                    if (order >= 2) {
                        // t_cur already holds T_order (advanced below).
                    }
                    f64* row = moments.data() + order * n_orders;
                    for (usize lambda = 0; lambda < n_orders; ++lambda) {
                        row[lambda] += t * scale * bessel[lambda];
                    }
                    if (order >= 1) {
                        const f64 next = 2.0 * x * t_cur - t_prev;
                        t_prev         = t_cur;
                        t_cur          = next;
                    }
                }
            }
#endif
            return moments;
        }

        [[nodiscard]] vec<f64> synthesize(const FilonGrid& grid, const vec<f64>& moments,
                                          usize n_columns) {
            const usize n = grid.n_nodes;
            vec<f64>    weights(n * n_columns, 0.0);
            const vec<f64> cheb = chebyshev_matrix(grid); // [n][i]
            for (usize i = 0; i < n; ++i) {
                f64* out = weights.data() + i * n_columns;
                for (usize order = 0; order < n; ++order) {
                    const f64 factor = (order == 0 ? 1.0 : 2.0) / static_cast<f64>(n)
                                       * cheb[order * n + i];
                    const f64* row = moments.data() + order * n_columns;
                    for (usize column = 0; column < n_columns; ++column) {
                        out[column] += factor * row[column];
                    }
                }
            }
            return weights;
        }

    } // namespace

    FilonGrid FilonGrid::make(f64 k_max, f64 scale, usize n_nodes, f64 omega) {
        if (!(k_max > 0.0) || !(scale > 0.0) || n_nodes < 2) {
            throw std::invalid_argument("FilonGrid needs k_max > 0, scale > 0, n_nodes >= 2");
        }
        if (!(omega >= 0.0) || !std::isfinite(omega)) {
            throw std::invalid_argument("FilonGrid needs omega >= 0 (0 = the full Coulomb operator)");
        }
        FilonGrid grid;
        grid.k_max   = k_max;
        grid.scale   = scale;
        grid.n_nodes = n_nodes;
        grid.omega   = omega;
        grid.x.resize(n_nodes);
        grid.theta.resize(n_nodes);
        grid.k.resize(n_nodes);
        const f64 theta_max = std::atan(k_max / scale);
        for (usize i = 0; i < n_nodes; ++i) {
            grid.x[i]     = std::cos(grid.phi(i));
            grid.theta[i] = theta_max * (1.0 + grid.x[i]) / 2.0;
            grid.k[i]     = scale * std::tan(grid.theta[i]);
        }
        return grid;
    }

    f64 FilonGrid::theta_max() const noexcept {
        return std::atan(k_max / scale);
    }

    f64 FilonGrid::operator_factor(f64 k) const noexcept {
        if (omega == 0.0) {
            return 1.0;
        }
        const f64 q = k / (2.0 * omega);
        return std::exp(-q * q);
    }

    f64 FilonGrid::phi(usize index) const noexcept {
        const f64 j = static_cast<f64>(n_nodes - 1 - index);
        return (2.0 * j + 1.0) * std::numbers::pi / (2.0 * static_cast<f64>(n_nodes));
    }

    void gauss_legendre(usize order, span<f64> nodes, span<f64> weights) {
        if (order == 0 || nodes.size() != order || weights.size() != order) {
            throw std::invalid_argument("gauss_legendre: bad sizes");
        }
        for (usize i = 0; i < order; ++i) {
            // Initial guess (Tricomi), then Newton on P_n.
            f64 x = std::cos(std::numbers::pi * (static_cast<f64>(i) + 0.75)
                             / (static_cast<f64>(order) + 0.5));
            f64 dp = 0.0;
            for (int iteration = 0; iteration < 100; ++iteration) {
                f64 p0 = 1.0;
                f64 p1 = x;
                for (usize n = 2; n <= order; ++n) {
                    const f64 p2 = ((2.0 * n - 1.0) * x * p1 - (n - 1.0) * p0) / static_cast<f64>(n);
                    p0           = p1;
                    p1           = p2;
                }
                // p1 = P_n(x), p0 = P_{n-1}(x)
                dp = static_cast<f64>(order) * (x * p1 - p0) / (x * x - 1.0);
                const f64 step = p1 / dp;
                x -= step;
                if (std::abs(step) < 1e-16) {
                    break;
                }
            }
            // Final derivative at the converged node.
            f64 p0 = 1.0;
            f64 p1 = x;
            for (usize n = 2; n <= order; ++n) {
                const f64 p2 = ((2.0 * n - 1.0) * x * p1 - (n - 1.0) * p0) / static_cast<f64>(n);
                p0           = p1;
                p1           = p2;
            }
            dp         = static_cast<f64>(order) * (x * p1 - p0) / (x * x - 1.0);
            nodes[i]   = x;
            weights[i] = 2.0 / ((1.0 - x * x) * dp * dp);
        }
        // Ascending order like numpy's leggauss.
        std::vector<usize> perm(order);
        for (usize i = 0; i < order; ++i) perm[i] = i;
        std::sort(perm.begin(), perm.end(), [&](usize a, usize b) { return nodes[a] < nodes[b]; });
        vec<f64> n_sorted(order), w_sorted(order);
        for (usize i = 0; i < order; ++i) {
            n_sorted[i] = nodes[perm[i]];
            w_sorted[i] = weights[perm[i]];
        }
        std::copy(n_sorted.begin(), n_sorted.end(), nodes.begin());
        std::copy(w_sorted.begin(), w_sorted.end(), weights.begin());
    }

    usize default_moment_panels(const FilonGrid& grid, f64 distance) {
        const usize poly = std::max<usize>(
            kMinPanels,
            static_cast<usize>(std::ceil(static_cast<f64>(grid.n_nodes) * std::numbers::pi / 5.0)));
        if (distance <= 0.0) {
            return poly;
        }
        const usize phase = static_cast<usize>(std::ceil(2.0 * distance * max_dk_dphi(grid)));
        return std::max(poly, phase);
    }

    vec<f64> chebyshev_matrix(const FilonGrid& grid) {
        const usize n = grid.n_nodes;
        vec<f64>    out(n * n);
        for (usize order = 0; order < n; ++order) {
            for (usize i = 0; i < n; ++i) {
                out[order * n + i] = std::cos(static_cast<f64>(order) * grid.phi(i));
            }
        }
        return out;
    }

    vec<f64> zero_displacement_weights(const FilonGrid& grid, usize n_panels) {
        if (n_panels == 0) {
            n_panels = default_moment_panels(grid, 0.0);
        }
        const usize n = grid.n_nodes;
        vec<f64>    moments(n, 0.0);
        const PhiQuadrature q = phi_quadrature(n_panels, kMomentPanelOrder);
        for (usize point = 0; point < q.phi.size(); ++point) {
            f64 k = 0.0, jac = 0.0;
            jacobian_and_k(grid, q.phi[point], k, jac);
            const f64 scale  = q.weight[point] * jac * grid.operator_factor(k);
            const f64 x      = std::cos(q.phi[point]);
            f64       t_prev = 1.0;
            f64       t_cur  = x;
            for (usize order = 0; order < n; ++order) {
                const f64 t = order == 0 ? 1.0 : (order == 1 ? x : t_cur);
                moments[order] += t * scale;
                if (order >= 1) {
                    const f64 next = 2.0 * x * t_cur - t_prev;
                    t_prev         = t_cur;
                    t_cur          = next;
                }
            }
        }
        return synthesize(grid, moments, 1);
    }

    vec<f64> moment_weights(const FilonGrid& grid, f64 distance, usize lambda_max,
                            usize n_panels) {
        if (distance < 0.0) {
            throw std::invalid_argument("moment_weights: negative distance");
        }
        const usize n_orders = lambda_max + 1;
        if (distance == 0.0) {
            vec<f64> weights(grid.n_nodes * n_orders, 0.0);
            const vec<f64> zero = zero_displacement_weights(grid, n_panels);
            for (usize i = 0; i < grid.n_nodes; ++i) {
                weights[i * n_orders] = zero[i];
            }
            return weights;
        }
        if (n_panels == 0) {
            n_panels = default_moment_panels(grid, distance);
        }
        // Single-threaded BLAS makes the chunked dgemm synthesis round the same
        // way whether this runs alone or inside build_moment_table's pool.
        const SingleThreadedBlasScope single_threaded_blas;
        return synthesize(grid, chebyshev_moments(grid, distance, lambda_max, n_panels), n_orders);
    }

    vec<f64> build_moment_table(const FilonGrid& grid, span<const f64> distances,
                                usize lambda_max, usize threads) {
        const usize n_orders = lambda_max + 1;
        const usize per      = grid.n_nodes * n_orders;
        vec<f64>    table(distances.size() * per);
        if (threads == 0) {
            threads = effective_hardware_threads(); // the cgroup CPU quota, not the machine
        }
        threads = std::min<usize>(threads, std::max<usize>(1, distances.size()));
        // Every host thread runs its own dgemm calls: keep BLAS itself single-threaded meanwhile.
        const SingleThreadedBlasScope single_threaded_blas;
        std::vector<std::thread> pool;
        std::exception_ptr       failure;
        std::mutex               failure_mutex;
        for (usize t = 0; t < threads; ++t) {
            pool.emplace_back([&, t] {
                try {
                    for (usize d = t; d < distances.size(); d += threads) {
                        const vec<f64> w = moment_weights(grid, distances[d], lambda_max);
                        std::copy(w.begin(), w.end(), table.begin() + d * per);
                    }
                } catch (...) {
                    const std::lock_guard<std::mutex> lock(failure_mutex);
                    failure = std::current_exception();
                }
            });
        }
        for (auto& worker : pool) {
            worker.join();
        }
        if (failure) {
            std::rethrow_exception(failure);
        }
        return table;
    }

    f64 moment_refinement_error(const FilonGrid& grid, f64 distance, usize lambda_max) {
        const usize panels = default_moment_panels(grid, distance);
        const vec<f64> coarse = moment_weights(grid, distance, lambda_max, panels);
        const vec<f64> fine   = moment_weights(grid, distance, lambda_max, 2 * panels);
        f64 worst = 0.0;
        for (usize i = 0; i < coarse.size(); ++i) {
            worst = std::max(worst, std::abs(coarse[i] - fine[i]));
        }
        return worst;
    }

} // namespace fourier_sto

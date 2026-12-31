#include "ft_eri/generator.hpp"

#include "cudax/check.cuh"
#include "cudax/pinned_buf.cuh"
#include "cudax/stream.cuh"
#include "ft_eri/math.hpp"
#include "fourier_sto/filon.hpp"
#include "fourier_sto/threads.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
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

        constexpr int kThreads     = 256;
        constexpr int kMaxShellL   = 8;   // local Legendre table bound (shells up to l = 8)
        constexpr int kMaxBesselL  = 48;  // lmax bound of the per-thread Bessel array
        constexpr int kMaxPolar    = 128; // projection_n_u bound of the per-thread density row
        constexpr int kMillerGuard = 40;
        constexpr int kSeriesTerms = 12;

        // ---- descriptors (host-built, uploaded once) -----------------------------

        /** One (block, slot): the bond frame with X at the origin and the slot's axial tables. */
        struct SlotJob {
            int32_t block;
            int32_t slot;
            int32_t same_center;
            int32_t axial_begin;
            int32_t axial_count;
            int32_t l_needed[2]; // highest shell l per centre role (A, B)
            double  z_a;
            double  z_b;
            double  separation;
        };

        /** One shell's axial factors on one centre role: (l + 1) tables from table_base. */
        struct AxialJob {
            int32_t role;
            int32_t n;
            int32_t l;
            int32_t table_base;
            double  alpha;
            double  norm;
        };

        /** One (product, channel) column of a block. */
        struct Column {
            int32_t slot;
            int32_t order;   // |M|: which Legendre rows project it
            int32_t table_a; // axial table of (shell_a, |m_a|) within its slot
            int32_t table_b;
            int32_t l_begin;
            int32_t l_end;
            int32_t l_step;
            int32_t row_stride; // n_values of the component (per k node)
            double  coefficient;
            int64_t payload_base; // component_value_offsets[c] + channel value_offset
        };

        /** One GEMM chunk: up to max_columns columns of one block (both slots), degrees l_min..l_max. */
        struct Chunk {
            int32_t block;
            int32_t column_begin;
            int32_t n_columns;
            int32_t l_min;
            int32_t l_max;
        };

        // ---- device numerics ------------------------------------------------------

        /** j_0..j_lmax by the three-regime hybrid of radial.spherical_bessel_all. */
        __device__ void spherical_bessel_all(int lmax, double x, double* out) {
            if (x == 0.0) {
                out[0] = 1.0;
                for (int l = 1; l <= lmax; ++l) out[l] = 0.0;
                return;
            }
            if (x < 0.5) {
                // Ascending series, fixed term count:
                // j_l = x^l/(2l+1)!! sum_q t_q, t_{q+1} = -t_q x^2 / (2(q+1)(2l+2q+3)).
                const double x2 = x * x;
                for (int l = 0; l <= lmax; ++l) {
                    double term  = 1.0;
                    double total = 1.0;
                    for (int q = 0; q < kSeriesTerms; ++q) {
                        term *= x2;
                        term *= -1.0 / (2.0 * (q + 1) * (2.0 * l + 2.0 * q + 3.0));
                        total += term;
                    }
                    out[l] = total;
                }
                double power            = 1.0;
                double double_factorial = 1.0;
                for (int l = 1; l <= lmax; ++l) {
                    power            = power * x;
                    double_factorial *= 2.0 * l + 1.0;
                    out[l] *= power / double_factorial;
                }
                return;
            }
            const double inverse = 1.0 / x;
            const double sin_x   = sin(x);
            const double cos_x   = cos(x);
            if (x >= static_cast<double>(lmax) + 1.0) {
                out[0] = sin_x * inverse;
                if (lmax >= 1) {
                    out[1] = (sin_x * inverse - cos_x) * inverse;
                    for (int l = 1; l < lmax; ++l) {
                        out[l + 1] = (out[l] * inverse) * (2.0 * l + 1.0) - out[l - 1];
                    }
                }
                return;
            }
            // Miller's downward recurrence from lmax + guard, normalized on the
            // larger closed-form anchor (j_0 and j_1 have no common zeros).
            const int start   = lmax + kMillerGuard;
            double    above   = 0.0;
            double    current = 1e-30;
            for (int l = start; l > 0; --l) {
                const double below = (current * inverse) * (2.0 * l + 1.0) - above;
                above              = current;
                current            = below;
                if (l - 1 <= lmax) out[l - 1] = current;
                if (fabs(current) > 1e250) {
                    above *= 1e-250;
                    current *= 1e-250;
                    for (int stored = l - 1; stored <= lmax; ++stored) out[stored] *= 1e-250;
                }
            }
            const double j0            = sin_x * inverse;
            const double j1            = (sin_x * inverse - cos_x) * inverse;
            const bool   use_j0        = fabs(j0) >= fabs(j1);
            const double anchor_true   = use_j0 ? j0 : j1;
            const double anchor_miller = use_j0 ? out[0] : (lmax >= 1 ? out[1] : out[0]);
            const double scale         = anchor_true / anchor_miller;
            for (int l = 0; l <= lmax; ++l) out[l] *= scale;
        }

        /** legendre.normalized_legendre_table at one argument: table[l * (lmax+1) + m] = Pbar_l^m(x). */
        __device__ void normalized_legendre_device(int lmax, double x, double* table) {
            const int    width     = lmax + 1;
            const double sin_theta = sqrt(fmax(0.0, 1.0 - x * x));
            for (int i = 0; i < width * width; ++i) table[i] = 0.0;
            double pmm = 0.28209479177387814; // 1 / sqrt(4 pi)
            for (int m = 0; m <= lmax; ++m) {
                if (m > 0) pmm = pmm * sin_theta * sqrt((2.0 * m + 1.0) / (2.0 * m));
                table[m * width + m] = pmm;
                if (m + 1 <= lmax) {
                    double previous = pmm;
                    double current  = sqrt(2.0 * m + 3.0) * x * pmm;
                    table[(m + 1) * width + m] = current;
                    for (int degree = m + 2; degree <= lmax; ++degree) {
                        const double a = sqrt((4.0 * degree * degree - 1.0)
                                              / (static_cast<double>(degree) * degree - static_cast<double>(m) * m));
                        const double a_prev = sqrt((4.0 * (degree - 1.0) * (degree - 1.0) - 1.0)
                                                   / ((degree - 1.0) * (degree - 1.0) - static_cast<double>(m) * m));
                        const double next = a * (x * current - previous / a_prev);
                        previous          = current;
                        current           = next;
                        table[degree * width + m] = current;
                    }
                }
            }
        }

        __device__ double becke_weight(double r_a, double r_b, double separation, int slot, int iterations) {
            double value = (r_a - r_b) / separation;
            value        = fmin(1.0, fmax(-1.0, value));
            for (int i = 0; i < iterations; ++i) value = 0.5 * (3.0 * value - value * value * value);
            const double weight_a = 0.5 * (1.0 - value);
            return slot == 0 ? weight_a : 1.0 - weight_a;
        }

        // ---- kernels ----------------------------------------------------------------

        /** B[L][k][r] = (w_r r r) s_k j_L(k_i r) for one block's radial grid (s_k = 1, or the tail's 1/v_k^2). */
        __global__ void bessel_table_kernel(const double* __restrict__ r_nodes, const double* __restrict__ r_weights,
                                            const double* __restrict__ k_nodes, const double* __restrict__ k_scale,
                                            int n_k, int n_r, size_t degree_stride, int lmax, double* __restrict__ table) {
            const int index = blockIdx.x * blockDim.x + threadIdx.x;
            if (index >= n_k * n_r) return;
            const int    k = index / n_r;
            const int    r = index % n_r;
            const double radius = r_nodes[r];
            double       values[kMaxBesselL + 1];
            spherical_bessel_all(lmax, k_nodes[k] * radius, values);
            const double weight = r_weights[r] * radius * radius * (k_scale == nullptr ? 1.0 : k_scale[k]);
            // Degree blocks are degree_stride apart (n_k x n_r_max of the pass); within one, [k][r] of this block.
            for (int l = 0; l <= lmax; ++l) {
                table[static_cast<size_t>(l) * degree_stride + index] = values[l] * weight;
            }
        }

        /**
         * Axial factors axial[table][u][r] = N r_c^{n-1} e^{-alpha r_c} Pbar_l^m(cos t_c)
         * for every (shell, m) of one slot on both centre roles, plus (two-centre
         * slots) the Becke switch weight[u][r]. One thread per (role, point),
         * point = u n_r + r: r is the fastest index so that the projection
         * kernel's threads (one per (column, r)) read every polar node of
         * their row from coalesced addresses — on the tail's 10-30k-node
         * radial grids the tables no longer fit the L2 cache and the former
         * [r][u] layout cost a cache line per thread and polar node.
         */
        __global__ void axial_kernel(SlotJob job, const AxialJob* __restrict__ jobs, const double* __restrict__ r_nodes,
                                     const double* __restrict__ u_nodes, int n_r, int n_u, int becke_iterations,
                                     double* __restrict__ axial, double* __restrict__ weight) {
            const int n_points = n_r * n_u;
            const int n_roles  = job.same_center ? 1 : 2;
            const int index    = blockIdx.x * blockDim.x + threadIdx.x;
            if (index >= n_points * n_roles) return;
            const int    role  = index / n_points;
            const int    point = index % n_points;
            const double r     = r_nodes[point % n_r];
            const double u     = u_nodes[point / n_r];
            const double rho   = r * sqrt(fmax(0.0, 1.0 - u * u));
            const double z     = r * u;
            const double dz    = z - (role == 0 ? job.z_a : job.z_b);
            const double dist  = sqrt(rho * rho + dz * dz);
            double       cosine = 1.0;
            if (dist > 0.0) cosine = dz / dist;
            cosine = fmin(1.0, fmax(-1.0, cosine));

            const int l_needed = job.l_needed[role];
            double    table[(kMaxShellL + 1) * (kMaxShellL + 1)];
            normalized_legendre_device(l_needed, cosine, table);
            const int    width = l_needed + 1;
            const double log_r = dist > 0.0 ? log(dist) : 0.0;
            for (int j = job.axial_begin; j < job.axial_begin + job.axial_count; ++j) {
                const AxialJob shell = jobs[j];
                if (shell.role != role) continue;
                double power = 1.0;
                if (shell.n != 1) power = dist > 0.0 ? exp((shell.n - 1) * log_r) : 0.0;
                const double radial = shell.norm * power * exp(-shell.alpha * dist);
                for (int m = 0; m <= shell.l; ++m) {
                    axial[static_cast<size_t>(shell.table_base + m) * n_points + point] = radial * table[shell.l * width + m];
                }
            }
            if (weight != nullptr && role == 0) {
                const double dz_b   = z - job.z_b;
                const double dist_b = sqrt(rho * rho + dz_b * dz_b);
                weight[point]       = becke_weight(dist, dist_b, job.separation, job.slot, becke_iterations);
            }
        }

        /**
         * Density and polar projection in one pass: for its (column, r) a thread
         * forms h[g] = axial_a axial_b (w_Becke) over the polar nodes and writes
         * rho[L][col][r] = sum_g W[L][M][g] h[g] for the column's own degrees
         * (l_begin..l_end step l_step; rows outside them are never read).
         */
        __global__ void project_kernel(const Column* __restrict__ columns, int column_begin, int n_columns,
                                       const double* __restrict__ axial, size_t slot_tables_stride,
                                       const double* __restrict__ weights, int n_points,
                                       const double* __restrict__ legendre, int m_max, int n_u, int n_r, int l_min,
                                       double* __restrict__ projected) {
            const int index = blockIdx.x * blockDim.x + threadIdx.x;
            if (index >= n_columns * n_r) return;
            const int    col = index / n_r;
            const int    r   = index % n_r;
            const Column c   = columns[column_begin + col];
            // axial is [slot][table][u][r] (r fastest); slot_tables_stride is one slot's extent in doubles.
            const double* a = axial + static_cast<size_t>(c.slot) * slot_tables_stride
                              + static_cast<size_t>(c.table_a) * n_points + static_cast<size_t>(r);
            const double* b = axial + static_cast<size_t>(c.slot) * slot_tables_stride
                              + static_cast<size_t>(c.table_b) * n_points + static_cast<size_t>(r);
            const double* w = weights == nullptr ? nullptr : weights + static_cast<size_t>(c.slot) * n_points + static_cast<size_t>(r);
            double h[kMaxPolar];
            for (int g = 0; g < n_u; ++g) {
                const size_t at    = static_cast<size_t>(g) * n_r;
                double       value = a[at] * b[at];
                if (w != nullptr) value *= w[at];
                h[g] = value;
            }
            for (int l = c.l_begin; l <= c.l_end; l += c.l_step) {
                const double* row = legendre + (static_cast<size_t>(l) * (m_max + 1) + c.order) * n_u;
                double        sum = 0.0;
                for (int g = 0; g < n_u; ++g) sum += row[g] * h[g];
                projected[(static_cast<size_t>(l - l_min) * n_columns + col) * n_r + r] = sum;
            }
        }

        /** payload[base + (k_row_offset + k) row_stride + j] = coefficient * R[L][col][k] for the column's degrees. */
        __global__ void scatter_kernel(const Column* __restrict__ columns, int column_begin, int n_columns, int l_min,
                                       int n_l, int n_k, int k_row_offset, const double* __restrict__ transformed,
                                       double* __restrict__ payload) {
            const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (index >= static_cast<size_t>(n_columns) * n_l * n_k) return;
            const int    col   = static_cast<int>(index / (static_cast<size_t>(n_l) * n_k));
            const int    rest  = static_cast<int>(index % (static_cast<size_t>(n_l) * n_k));
            const int    l_rel = rest / n_k;
            const int    k     = rest % n_k;
            const Column c     = columns[column_begin + col];
            const int    l     = l_min + l_rel;
            if (l < c.l_begin || l > c.l_end || (l - c.l_begin) % c.l_step != 0) return;
            const int j = (l - c.l_begin) / c.l_step;
            payload[c.payload_base + static_cast<int64_t>(k_row_offset + k) * c.row_stride + j] =
                c.coefficient * transformed[(static_cast<size_t>(l_rel) * n_columns + col) * n_k + k];
        }

        /**
         * Tail pass: the chunk's densities as one matrix H[g][col][r] (r fastest)
         * so that the polar projection is one GEMM per azimuthal order,
         * rho[L][col][r] = sum_g W[L][M][g] H[g][col][r]  (the original Python implementation's own
         * formulation) — the per-thread polar loop of project_kernel keeps a
         * 48-double private array per (column, r) thread, which on the tail's
         * 10-30k-node grids spills out of L1 and ran 30x below bandwidth.
         */
        __global__ void density_kernel(const Column* __restrict__ columns, int column_begin, int n_columns,
                                       const double* __restrict__ axial, size_t slot_tables_stride,
                                       const double* __restrict__ weights, int n_points, int n_u, int n_r,
                                       double* __restrict__ density) {
            const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const size_t total = static_cast<size_t>(n_u) * n_columns * n_r;
            if (index >= total) return;
            const int    r   = static_cast<int>(index % n_r);
            const int    col = static_cast<int>((index / n_r) % n_columns);
            const int    g   = static_cast<int>(index / (static_cast<size_t>(n_r) * n_columns));
            const Column c   = columns[column_begin + col];
            const size_t at  = static_cast<size_t>(g) * n_r + r;
            const double* a  = axial + static_cast<size_t>(c.slot) * slot_tables_stride + static_cast<size_t>(c.table_a) * n_points;
            const double* b  = axial + static_cast<size_t>(c.slot) * slot_tables_stride + static_cast<size_t>(c.table_b) * n_points;
            double value     = a[at] * b[at];
            if (weights != nullptr) value *= weights[static_cast<size_t>(c.slot) * n_points + at];
            density[index] = value;
        }

        /**
         * Tail pass: the radial transform R[L][col][k] = sum_r B_L[k][r] rho_L[col][r]
         * as a split reduction — one block per (column, degree), its threads
         * striding over the 10-30k radial nodes with coalesced reads of the
         * Bessel row (shared by every column of the chunk, L2-resident) and
         * the projected density, n_k partial sums per thread in registers, a
         * fixed-order block reduction at the end (deterministic). cuBLAS's
         * batched n_k x n_cols GEMMs over K = n_r could not parallelize that
         * reduction and ran 25x below bandwidth on the tail grids.
         */
        constexpr int kReduceTile = 2048; // radial nodes per block of the split reduction

        template<int kTailMaxK>
        __global__ void transform_reduce_kernel(int n_k, int n_r, size_t degree_stride, int n_columns, int n_tiles,
                                                const double* __restrict__ bessel, const double* __restrict__ projected,
                                                double* __restrict__ partials) {
            const int     col   = blockIdx.x;
            const int     l_rel = blockIdx.y;
            const int     tile  = blockIdx.z;
            const double* b     = bessel + static_cast<size_t>(l_rel) * degree_stride; // [k][r] of this degree
            const double* rho   = projected + (static_cast<size_t>(l_rel) * n_columns + col) * n_r;
            const int     r_end = min(n_r, (tile + 1) * kReduceTile);
            double        acc[kTailMaxK];
            for (int k = 0; k < kTailMaxK; ++k) acc[k] = 0.0;
            for (int r = tile * kReduceTile + threadIdx.x; r < r_end; r += blockDim.x) {
                const double value = rho[r];
                for (int k = 0; k < n_k; ++k) acc[k] += b[static_cast<size_t>(k) * n_r + r] * value;
            }
            __shared__ double partial[256];
            double* out = partials + ((static_cast<size_t>(tile) * gridDim.y + l_rel) * n_columns + col) * n_k;
            for (int k = 0; k < n_k; ++k) {
                partial[threadIdx.x] = acc[k];
                __syncthreads();
                for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
                    if (threadIdx.x < static_cast<unsigned>(stride)) partial[threadIdx.x] += partial[threadIdx.x + stride];
                    __syncthreads();
                }
                if (threadIdx.x == 0) out[k] = partial[0];
                __syncthreads();
            }
            (void)n_tiles;
        }

        /** Stacked-degree GEMM output C[(L' k), (L col)], ldc = n_l n_k: the diagonal blocks are the transforms. */
        __global__ void scatter_stacked_kernel(const Column* __restrict__ columns, int column_begin, int n_columns,
                                               int l_min, int n_l, int n_k, int k_row_offset,
                                               const double* __restrict__ stacked, double* __restrict__ payload) {
            const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (index >= static_cast<size_t>(n_columns) * n_l * n_k) return;
            const int    col   = static_cast<int>(index / (static_cast<size_t>(n_l) * n_k));
            const int    rest  = static_cast<int>(index % (static_cast<size_t>(n_l) * n_k));
            const int    l_rel = rest / n_k;
            const int    k     = rest % n_k;
            const Column c     = columns[column_begin + col];
            const int    l     = l_min + l_rel;
            if (l < c.l_begin || l > c.l_end || (l - c.l_begin) % c.l_step != 0) return;
            const int    j     = (l - c.l_begin) / c.l_step;
            const size_t ldc   = static_cast<size_t>(n_l) * n_k;
            payload[c.payload_base + static_cast<int64_t>(k_row_offset + k) * c.row_stride + j] =
                c.coefficient * stacked[(static_cast<size_t>(l_rel) * n_columns + col) * ldc + static_cast<size_t>(l_rel) * n_k + k];
        }

        /** transformed[(L col) k] = sum over tiles of the partial sums, in tile order. */
        __global__ void reduce_tiles_kernel(int n_tiles, size_t values_per_tile, const double* __restrict__ partials,
                                            double* __restrict__ transformed) {
            const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (index >= values_per_tile) return;
            double sum = 0.0;
            for (int t = 0; t < n_tiles; ++t) sum += partials[static_cast<size_t>(t) * values_per_tile + index];
            transformed[index] = sum;
        }

        __global__ void fill_nan_kernel(double* __restrict__ values, size_t count) {
            const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (index < count) values[index] = nan("");
        }

        [[nodiscard]] unsigned blocks_for(size_t threads) {
            return static_cast<unsigned>((threads + kThreads - 1) / kThreads);
        }

        // ---- per-stream resources ----------------------------------------------------

        struct StreamSet {
            cudax::Stream            stream;
            cublasHandle_t           blas = nullptr;
            cudax::DeviceBuf<double> bessel;      // [lmax+1][n_k][n_r]
            cudax::DeviceBuf<double> axial;       // [2][max_tables][n_points]
            cudax::DeviceBuf<double> weights;     // [2][n_points]
            cudax::DeviceBuf<double> projected;   // [lmax+1][max_columns][n_r]
            cudax::DeviceBuf<double> transformed; // [lmax+1][max_columns][n_k]
            cudax::DeviceBuf<double> density;     // fast path only: [n_u][max_columns][n_r]
            cudax::DeviceBuf<double> partials;    // fast path, split reduction: [n_tiles][lmax+1][max_columns][n_k]
            cudax::DeviceBuf<double> stacked;     // fast path, stacked GEMM: [lmax+1][max_columns][lmax+1][n_k]

            StreamSet() = default;
            StreamSet(const StreamSet&)            = delete;
            StreamSet& operator=(const StreamSet&) = delete;
            ~StreamSet() {
                if (blas != nullptr) (void)cublasDestroy(blas);
            }
            [[nodiscard]] size_t bytes() const noexcept {
                return bessel.size_bytes() + axial.size_bytes() + weights.size_bytes() + projected.size_bytes()
                       + transformed.size_bytes() + density.size_bytes() + partials.size_bytes() + stacked.size_bytes();
            }
        };

        struct Descriptors {
            std::vector<SlotJob>  slots;
            std::vector<AxialJob> axial_jobs;
            std::vector<Column>   columns;
            std::vector<Chunk>    chunks;
            std::vector<int32_t>  block_slot_begin;  // [B + 1] into slots
            std::vector<int32_t>  block_chunk_begin; // [B + 1] into chunks
            size_t                max_tables  = 0;
            size_t                max_columns = 0;
        };

        [[nodiscard]] Descriptors build_descriptors(const AssembledCache& assembled, size_t max_chunk_columns) {
            const GlobalLayout&    global = assembled.global;
            const CanonicalLayout& canon  = assembled.canonical;
            Descriptors            d;
            d.block_slot_begin.push_back(0);
            d.block_chunk_begin.push_back(0);
            for (size_t block = 0; block < global.n_blocks(); ++block) {
                const BlockGeometry& geometry      = assembled.blocks[block];
                const bool           same          = global.block_same_center(block);
                const size_t         product_begin = static_cast<size_t>(canon.block_product_offsets[block]);
                const size_t         product_end   = static_cast<size_t>(canon.block_product_offsets[block + 1]);
                std::vector<Column>  block_columns;
                for (int slot = 0; slot < (same ? 1 : 2); ++slot) {
                    SlotJob job{};
                    job.block       = static_cast<int32_t>(block);
                    job.slot        = slot;
                    job.same_center = same ? 1 : 0;
                    job.separation  = geometry.separation;
                    job.z_a         = slot == 0 ? 0.0 : -geometry.separation;
                    job.z_b         = slot == 0 ? geometry.separation : 0.0;
                    job.axial_begin = static_cast<int32_t>(d.axial_jobs.size());
                    job.l_needed[0] = 0;
                    job.l_needed[1] = 0;

                    // Axial tables: (role, shell) -> first table index. Same-centre
                    // blocks have one role (both orbitals share the centre).
                    std::map<std::pair<int, int32_t>, int32_t> table_base;
                    int32_t                                    n_tables = 0;
                    const auto add_shell = [&](int role, int32_t shell_id) {
                        const std::pair<int, int32_t> key{role, shell_id};
                        if (table_base.contains(key)) return;
                        const Shell& shell = canon.shells[static_cast<size_t>(shell_id)];
                        table_base[key]    = n_tables;
                        d.axial_jobs.push_back(AxialJob{role, shell.n, shell.l, n_tables, shell.alpha, shell.norm});
                        n_tables += shell.l + 1;
                        job.l_needed[role] = std::max<int32_t>(job.l_needed[role], shell.l);
                    };
                    for (size_t p = product_begin; p < product_end; ++p) {
                        add_shell(0, canon.products[p].shell_a);
                        add_shell(same ? 0 : 1, canon.products[p].shell_b);
                    }
                    job.axial_count = static_cast<int32_t>(d.axial_jobs.size()) - job.axial_begin;
                    d.max_tables    = std::max<size_t>(d.max_tables, static_cast<size_t>(n_tables));
                    d.slots.push_back(job);

                    // The slot's (product, channel) columns, grouped by azimuthal order.
                    const int64_t component_begin = canon.block_slot_component_begin[2 * block + static_cast<size_t>(slot)];
                    if (component_begin < 0) {
                        throw std::runtime_error("block slot without canonical components");
                    }
                    std::map<int, std::vector<Column>> groups;
                    for (size_t p = product_begin; p < product_end; ++p) {
                        const CanonicalProduct& product   = canon.products[p];
                        const Signature&        signature = canon.signatures[static_cast<size_t>(product.signature_id)];
                        const size_t component = static_cast<size_t>(component_begin) + static_cast<size_t>(product.product_index);
                        const int32_t base_a   = table_base.at({0, product.shell_a}) + std::abs(product.m_a);
                        const int32_t base_b   = table_base.at({same ? 0 : 1, product.shell_b}) + std::abs(product.m_b);
                        for (const Channel& channel : signature.channels) {
                            Column column{};
                            column.slot         = slot;
                            column.order        = std::abs(channel.signed_order);
                            column.table_a      = base_a;
                            column.table_b      = base_b;
                            column.l_begin      = channel.l_begin;
                            column.l_end        = channel.l_end;
                            column.l_step       = channel.l_step;
                            column.row_stride   = canon.component_n_values[component];
                            column.coefficient  = channel.coefficient;
                            column.payload_base = canon.component_value_offsets[component] + channel.value_offset;
                            groups[column.order].push_back(column);
                        }
                    }
                    for (const auto& [order, columns] : groups) {
                        block_columns.insert(block_columns.end(), columns.begin(), columns.end());
                    }
                }
                d.block_slot_begin.push_back(static_cast<int32_t>(d.slots.size()));

                for (size_t begin = 0; begin < block_columns.size(); begin += max_chunk_columns) {
                    const size_t end = std::min(block_columns.size(), begin + max_chunk_columns);
                    Chunk        chunk{};
                    chunk.block        = static_cast<int32_t>(block);
                    chunk.column_begin = static_cast<int32_t>(d.columns.size());
                    chunk.n_columns    = static_cast<int32_t>(end - begin);
                    chunk.l_min        = block_columns[begin].l_begin;
                    chunk.l_max        = block_columns[begin].l_end;
                    for (size_t i = begin; i < end; ++i) {
                        chunk.l_min = std::min(chunk.l_min, block_columns[i].l_begin);
                        chunk.l_max = std::max(chunk.l_max, block_columns[i].l_end);
                        d.columns.push_back(block_columns[i]);
                    }
                    d.max_columns = std::max<size_t>(d.max_columns, static_cast<size_t>(chunk.n_columns));
                    d.chunks.push_back(chunk);
                }
                d.block_chunk_begin.push_back(static_cast<int32_t>(d.chunks.size()));
            }
            return d;
        }

        template<typename T>
        [[nodiscard]] cudax::DeviceBuf<T> upload(const std::vector<T>& values) {
            cudax::DeviceBuf<T> buffer(values.size());
            buffer.copy_from_host(std::span<const T>{values});
            return buffer;
        }

    
        // ---- one generation pass: a set of k rows on per-block radial grids --------

        /** The k rows one pass produces: nodes, per-node scale, payload row offset, radial grids, scope. */
        struct RowPass {
            std::vector<double>            k_nodes;
            std::vector<double>            k_scale;             // empty = 1 for every node
            int                            k_row_offset        = 0;
            std::vector<const RadialGrid*> grids;               // per block
            bool                           include_same_center = true;
            size_t                         max_columns         = 512;
            size_t                         streams             = 3;
            size_t                         scratch_budget      = 0; // bytes over all streams; 0 = uncapped
            bool                           profile             = false;
            /**
             * GEMM-based projection and stacked-degree radial transform (the
             * tail pass; its summation orders differ from the per-thread
             * kernels, so the low band keeps the original kernels bitwise).
             */
            bool                           fast                = false;
            int                            transform           = 1; // fast path: 0 per-degree GEMMs, 1 stacked GEMM, 2 split reduction
        };

        struct PassReport {
            double prepare_ms = 0.0, device_ms = 0.0;
            double bessel_ms = 0.0, axial_ms = 0.0, project_ms = 0.0, transform_ms = 0.0, scatter_ms = 0.0;
            size_t scratch_bytes = 0, descriptor_bytes = 0, n_slots = 0, n_units = 0, n_columns = 0, max_unit_columns = 0,
                   max_slot_tables = 0, streams = 0, n_r_max = 0, n_r_total = 0, blocks = 0;
        };

        [[nodiscard]] size_t stream_scratch_bytes(int lmax, size_t n_k, size_t n_r_max, size_t n_u, size_t max_tables,
                                                  size_t max_columns, bool fast) {
            const size_t n_points = n_r_max * n_u;
            const size_t n_l      = static_cast<size_t>(lmax + 1);
            return sizeof(double) * (n_l * n_k * n_r_max + 2 * max_tables * n_points + 2 * n_points
                                     + n_l * max_columns * n_r_max + n_l * max_columns * n_k
                                     + (fast ? n_u * max_columns * n_r_max + n_l * n_l * n_k * max_columns : 0));
        }

        PassReport run_pass(const PlanData& plan, const AssembledCache& assembled, const RowPass& pass,
                            cudax::DeviceBuf<f64>& payload, const cudax::DeviceBuf<double>& u_nodes_dev,
                            const cudax::DeviceBuf<double>& legendre_dev, int n_u) {
            const auto              prepare_start = Clock::now();
            const CanonicalLayout&  canon         = assembled.canonical;
            const GlobalLayout&     global        = assembled.global;
            const NumericalOptions& numerical     = plan.options;
            const int    lmax     = canon.lmax;
            const int    m_max    = canon.m_max;
            const int    n_k      = static_cast<int>(pass.k_nodes.size());
            const size_t n_blocks = global.n_blocks();
            PassReport   out;

            // Radial grids, concatenated with per-block offsets (the tail grids differ in size).
            std::vector<size_t> r_offset(n_blocks + 1, 0);
            size_t              n_r_max = 0;
            for (size_t block = 0; block < n_blocks; ++block) {
                const RadialGrid& grid = *pass.grids[block];
                r_offset[block + 1]    = r_offset[block] + grid.nodes.size();
                const bool counted = pass.include_same_center || !global.block_same_center(block);
                if (counted) {
                    n_r_max = std::max(n_r_max, grid.nodes.size());
                    out.n_r_total += grid.nodes.size();
                    ++out.blocks;
                }
            }
            std::vector<double> r_all(r_offset.back()), w_all(r_offset.back());
            for (size_t block = 0; block < n_blocks; ++block) {
                const RadialGrid& grid = *pass.grids[block];
                std::copy(grid.nodes.begin(), grid.nodes.end(), r_all.begin() + static_cast<std::ptrdiff_t>(r_offset[block]));
                std::copy(grid.weights.begin(), grid.weights.end(), w_all.begin() + static_cast<std::ptrdiff_t>(r_offset[block]));
            }
            if (out.blocks == 0) {
                return out;
            }
            const size_t n_points = n_r_max * static_cast<size_t>(n_u);

            // Scratch: fit the per-stream sets into the budget by narrowing the GEMM chunks, then by fewer streams.
            size_t max_columns = pass.max_columns;
            size_t n_streams   = std::min(pass.streams, std::max<size_t>(1, out.blocks));
            const Descriptors   probe = build_descriptors(assembled, max_columns); // max_tables is chunk independent
            if (pass.scratch_budget > 0) {
                while (max_columns > 8
                       && stream_scratch_bytes(lmax, n_k, n_r_max, n_u, probe.max_tables, max_columns, pass.fast) * n_streams > pass.scratch_budget) {
                    max_columns /= 2;
                }
                while (n_streams > 1
                       && stream_scratch_bytes(lmax, n_k, n_r_max, n_u, probe.max_tables, max_columns, pass.fast) * n_streams > pass.scratch_budget) {
                    --n_streams;
                }
            }
            const Descriptors d = max_columns == pass.max_columns ? probe : build_descriptors(assembled, max_columns);

            const cudax::DeviceBuf<double>   r_all_dev      = upload(r_all);
            const cudax::DeviceBuf<double>   w_all_dev      = upload(w_all);
            const cudax::DeviceBuf<double>   k_nodes_dev    = upload(pass.k_nodes);
            cudax::DeviceBuf<double>         k_scale_dev;
            if (!pass.k_scale.empty()) {
                k_scale_dev = upload(pass.k_scale);
            }
            const cudax::DeviceBuf<AxialJob> axial_jobs_dev = upload(d.axial_jobs);
            const cudax::DeviceBuf<Column>   columns_dev    = upload(d.columns);

            std::vector<std::unique_ptr<StreamSet>> sets;
            size_t                                  scratch_bytes = 0;
            for (size_t s = 0; s < n_streams; ++s) {
                auto set = std::make_unique<StreamSet>();
                FT_CUBLAS_CHECK(cublasCreate(&set->blas));
                FT_CUBLAS_CHECK(cublasSetStream(set->blas, set->stream.get()));
                FT_CUBLAS_CHECK(cublasSetPointerMode(set->blas, CUBLAS_POINTER_MODE_HOST));
                set->bessel      = cudax::DeviceBuf<double>(static_cast<size_t>(lmax + 1) * n_k * n_r_max);
                set->axial       = cudax::DeviceBuf<double>(2 * d.max_tables * n_points);
                set->weights     = cudax::DeviceBuf<double>(2 * n_points);
                set->projected   = cudax::DeviceBuf<double>(static_cast<size_t>(lmax + 1) * max_columns * n_r_max);
                set->transformed = cudax::DeviceBuf<double>(static_cast<size_t>(lmax + 1) * max_columns * n_k);
                if (pass.fast) {
                    set->density = cudax::DeviceBuf<double>(static_cast<size_t>(n_u) * max_columns * n_r_max);
                    const size_t n_tiles = (n_r_max + kReduceTile - 1) / kReduceTile;
                    if (pass.transform == 2) {
                        set->partials = cudax::DeviceBuf<double>(n_tiles * static_cast<size_t>(lmax + 1) * max_columns * n_k);
                    } else if (pass.transform == 1) {
                        set->stacked = cudax::DeviceBuf<double>(static_cast<size_t>(lmax + 1) * max_columns * (lmax + 1) * n_k);
                    }
                }
                // Rows of `projected` a chunk never writes (degrees outside a column's
                // channel) still enter its GEMM; they must hold finite numbers.
                set->projected.zero();
                scratch_bytes += set->bytes();
                sets.push_back(std::move(set));
            }
            CUDAX_CHECK(cudaDeviceSynchronize()); // uploads + fills complete before the block loop
            out.prepare_ms = since_ms(prepare_start);

            // ---- block loop: largest blocks first, round-robin over the streams ---------
            std::vector<size_t> order;
            for (size_t block = 0; block < n_blocks; ++block) {
                if (pass.include_same_center || !global.block_same_center(block)) order.push_back(block);
            }
            std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                return canon.block_product_offsets[a + 1] - canon.block_product_offsets[a]
                       > canon.block_product_offsets[b + 1] - canon.block_product_offsets[b];
            });

            const auto        device_start = Clock::now();
            const double      one = 1.0, zero = 0.0;
            cudax::StageTimer timer;
            const int         becke_iterations   = numerical.becke_iterations_value();
            const size_t      slot_tables_stride = d.max_tables * n_points;
            for (size_t i = 0; i < order.size(); ++i) {
                const size_t  block     = order[i];
                StreamSet&    set       = *sets[i % n_streams];
                cudaStream_t  stream    = set.stream.get();
                const int     n_r       = static_cast<int>(r_offset[block + 1] - r_offset[block]);
                const int     n_pts     = n_r * n_u;
                const double* r_nodes   = r_all_dev.data() + r_offset[block];
                const double* r_weights = w_all_dev.data() + r_offset[block];
                const bool    same      = global.block_same_center(block);
                double*       weights   = same ? nullptr : set.weights.data();

                // Degree stride of the Bessel table: the pass maximum (per-degree batched GEMM) or
                // this block's n_k x n_r so the stacked GEMM sees one (n_r x n_l n_k) operand.
                const size_t degree_stride = pass.fast ? static_cast<size_t>(n_k) * n_r : static_cast<size_t>(n_k) * n_r_max;
                timer.time(pass.profile, stream, out.bessel_ms, [&] {
                    bessel_table_kernel<<<blocks_for(static_cast<size_t>(n_k) * n_r), kThreads, 0, stream>>>(
                        r_nodes, r_weights, k_nodes_dev.data(), pass.k_scale.empty() ? nullptr : k_scale_dev.data(), n_k, n_r,
                        degree_stride, lmax, set.bessel.data());
                    CUDAX_CHECK(cudaGetLastError());
                });
                for (int32_t s = d.block_slot_begin[block]; s < d.block_slot_begin[block + 1]; ++s) {
                    const SlotJob& job = d.slots[static_cast<size_t>(s)];
                    timer.time(pass.profile, stream, out.axial_ms, [&] {
                        const int n_roles = job.same_center ? 1 : 2;
                        axial_kernel<<<blocks_for(static_cast<size_t>(n_pts) * n_roles), kThreads, 0, stream>>>(
                            job, axial_jobs_dev.data(), r_nodes, u_nodes_dev.data(), n_r, n_u, becke_iterations,
                            set.axial.data() + static_cast<size_t>(job.slot) * slot_tables_stride,
                            weights == nullptr ? nullptr : weights + static_cast<size_t>(job.slot) * static_cast<size_t>(n_pts));
                        CUDAX_CHECK(cudaGetLastError());
                    });
                }
                for (int32_t c = d.block_chunk_begin[block]; c < d.block_chunk_begin[block + 1]; ++c) {
                    const Chunk& chunk = d.chunks[static_cast<size_t>(c)];
                    const int    n_l   = chunk.l_max - chunk.l_min + 1;
                    if (pass.fast) {
                        const size_t width = static_cast<size_t>(chunk.n_columns) * n_r; // N of the projection GEMM
                        timer.time(pass.profile, stream, out.project_ms, [&] {
                            density_kernel<<<blocks_for(static_cast<size_t>(n_u) * chunk.n_columns * n_r), kThreads, 0, stream>>>(
                                columns_dev.data(), chunk.column_begin, chunk.n_columns, set.axial.data(), slot_tables_stride, weights,
                                n_pts, n_u, n_r, set.density.data());
                            CUDAX_CHECK(cudaGetLastError());
                            // rho^T (N x n_l) = H^T (N x n_u) W_M^T (n_u x n_l) per run of columns sharing the azimuthal order M:
                            // H is column-major (N x n_u) with ld N (the [g][col][r] layout), W_M^T is the strided view of the
                            // weighted Legendre table (element (g, l) at ((l_min + l)(m_max+1) + M) n_u + g).
                            int begin = 0;
                            while (begin < chunk.n_columns) {
                                const int order = d.columns[static_cast<size_t>(chunk.column_begin + begin)].order;
                                int       end   = begin + 1;
                                while (end < chunk.n_columns && d.columns[static_cast<size_t>(chunk.column_begin + end)].order == order) ++end;
                                const int m_run = static_cast<int>((end - begin) * n_r);
                                FT_CUBLAS_CHECK(cublasDgemm(set.blas, CUBLAS_OP_N, CUBLAS_OP_N, m_run, n_l, n_u, &one,
                                                            set.density.data() + static_cast<size_t>(begin) * n_r, static_cast<int>(width),
                                                            legendre_dev.data() + (static_cast<size_t>(chunk.l_min) * (m_max + 1) + order) * n_u,
                                                            (m_max + 1) * n_u, &zero, set.projected.data() + static_cast<size_t>(begin) * n_r,
                                                            static_cast<int>(width)));
                                begin = end;
                            }
                        });
                        // R[L][col][k] = sum_r B_L[k][r] rho_L[col][r] by the selected strategy.
                        const double* bessel_l_min = set.bessel.data() + static_cast<size_t>(chunk.l_min) * degree_stride;
                        timer.time(pass.profile, stream, out.transform_ms, [&] {
                            if (pass.transform == 0) {
                                // One cuBLAS GEMM per degree (cuBLAS may split K for the skinny shape).
                                for (int l = 0; l < n_l; ++l) {
                                    FT_CUBLAS_CHECK(cublasDgemm(set.blas, CUBLAS_OP_T, CUBLAS_OP_N, n_k, chunk.n_columns, n_r, &one,
                                                                bessel_l_min + static_cast<size_t>(l) * degree_stride, n_r,
                                                                set.projected.data() + static_cast<size_t>(l) * chunk.n_columns * n_r, n_r, &zero,
                                                                set.transformed.data() + static_cast<size_t>(l) * chunk.n_columns * n_k, n_k));
                                }
                            } else if (pass.transform == 1) {
                                // One stacked-degree GEMM: C[(L' k), (L col)]; the diagonal degree blocks are the transforms.
                                FT_CUBLAS_CHECK(cublasDgemm(set.blas, CUBLAS_OP_T, CUBLAS_OP_N, n_l * n_k, n_l * chunk.n_columns, n_r, &one,
                                                            bessel_l_min, n_r, set.projected.data(), n_r, &zero, set.stacked.data(), n_l * n_k));
                            } else {
                                const int  n_tiles = (n_r + kReduceTile - 1) / kReduceTile;
                                const dim3 grid(static_cast<unsigned>(chunk.n_columns), static_cast<unsigned>(n_l), static_cast<unsigned>(n_tiles));
                                if (n_k <= 16) {
                                    transform_reduce_kernel<16><<<grid, 256, 0, stream>>>(n_k, n_r, degree_stride, chunk.n_columns, n_tiles,
                                                                                           bessel_l_min, set.projected.data(), set.partials.data());
                                } else if (n_k <= 32) {
                                    transform_reduce_kernel<32><<<grid, 256, 0, stream>>>(n_k, n_r, degree_stride, chunk.n_columns, n_tiles,
                                                                                           bessel_l_min, set.projected.data(), set.partials.data());
                                } else {
                                    transform_reduce_kernel<64><<<grid, 256, 0, stream>>>(n_k, n_r, degree_stride, chunk.n_columns, n_tiles,
                                                                                           bessel_l_min, set.projected.data(), set.partials.data());
                                }
                                CUDAX_CHECK(cudaGetLastError());
                                const size_t values = static_cast<size_t>(n_l) * chunk.n_columns * n_k;
                                reduce_tiles_kernel<<<blocks_for(values), kThreads, 0, stream>>>(n_tiles, values, set.partials.data(),
                                                                                                  set.transformed.data());
                                CUDAX_CHECK(cudaGetLastError());
                            }
                        });
                        timer.time(pass.profile, stream, out.scatter_ms, [&] {
                            if (pass.transform == 1) {
                                scatter_stacked_kernel<<<blocks_for(static_cast<size_t>(chunk.n_columns) * n_l * n_k), kThreads, 0, stream>>>(
                                    columns_dev.data(), chunk.column_begin, chunk.n_columns, chunk.l_min, n_l, n_k, pass.k_row_offset,
                                    set.stacked.data(), payload.data());
                            } else {
                                scatter_kernel<<<blocks_for(static_cast<size_t>(chunk.n_columns) * n_l * n_k), kThreads, 0, stream>>>(
                                    columns_dev.data(), chunk.column_begin, chunk.n_columns, chunk.l_min, n_l, n_k, pass.k_row_offset,
                                    set.transformed.data(), payload.data());
                            }
                            CUDAX_CHECK(cudaGetLastError());
                        });
                        continue;
                    }
                    timer.time(pass.profile, stream, out.project_ms, [&] {
                        project_kernel<<<blocks_for(static_cast<size_t>(chunk.n_columns) * n_r), kThreads, 0, stream>>>(
                            columns_dev.data(), chunk.column_begin, chunk.n_columns, set.axial.data(), slot_tables_stride,
                            weights, n_pts, legendre_dev.data(), m_max, n_u, n_r, chunk.l_min, set.projected.data());
                        CUDAX_CHECK(cudaGetLastError());
                    });
                    // R[L][col][k] = sum_r rho[L][col][r] B_L[k][r]: per L, C(n_k x n_cols) = B^T(n_k x n_r) rho(n_r x n_cols).
                    timer.time(pass.profile, stream, out.transform_ms, [&] {
                        FT_CUBLAS_CHECK(cublasDgemmStridedBatched(
                            set.blas, CUBLAS_OP_T, CUBLAS_OP_N, n_k, chunk.n_columns, n_r, &one,
                            set.bessel.data() + static_cast<size_t>(chunk.l_min) * n_k * n_r_max, n_r,
                            static_cast<long long>(n_k) * n_r_max, set.projected.data(), n_r,
                            static_cast<long long>(chunk.n_columns) * n_r, &zero, set.transformed.data(), n_k,
                            static_cast<long long>(n_k) * chunk.n_columns, n_l));
                    });
                    timer.time(pass.profile, stream, out.scatter_ms, [&] {
                        scatter_kernel<<<blocks_for(static_cast<size_t>(chunk.n_columns) * n_l * n_k), kThreads, 0, stream>>>(
                            columns_dev.data(), chunk.column_begin, chunk.n_columns, chunk.l_min, n_l, n_k, pass.k_row_offset,
                            set.transformed.data(), payload.data());
                        CUDAX_CHECK(cudaGetLastError());
                    });
                }
            }
            for (auto& set : sets) {
                CUDAX_CHECK(cudaStreamSynchronize(set->stream.get()));
            }
            out.device_ms        = since_ms(device_start);
            out.scratch_bytes    = scratch_bytes;
            out.descriptor_bytes = axial_jobs_dev.size_bytes() + columns_dev.size_bytes() + r_all_dev.size_bytes() + w_all_dev.size_bytes();
            out.n_slots          = d.slots.size();
            out.n_units          = d.chunks.size();
            out.n_columns        = d.columns.size();
            out.max_unit_columns = d.max_columns;
            out.max_slot_tables  = d.max_tables;
            out.streams          = n_streams;
            out.n_r_max          = n_r_max;
            return out;
        }

    } // namespace

    cudax::DeviceBuf<f64> generate_payload(const PlanData& plan, const AssembledCache& assembled,
                                           const GeneratorOptions& options, GeneratorReport* report) {
        const auto              prepare_start = Clock::now();
        const CanonicalLayout&  canon         = assembled.canonical;
        const NumericalOptions& numerical     = plan.options;
        const int    lmax     = canon.lmax;
        const int    m_max    = canon.m_max;
        const int    n_u      = numerical.projection_n_u_value();
        const int    n_r      = numerical.radial_panels_value() * numerical.radial_order_value();
        const size_t n_blocks = assembled.global.n_blocks();
        if (lmax > kMaxBesselL) {
            throw std::runtime_error("generator supports lmax <= " + std::to_string(kMaxBesselL));
        }
        if (n_u > kMaxPolar) {
            throw std::runtime_error("generator supports projection_n_u <= " + std::to_string(kMaxPolar));
        }
        for (const Shell& shell : canon.shells) {
            if (shell.l > kMaxShellL) {
                throw std::runtime_error("generator supports shells up to l = " + std::to_string(kMaxShellL));
            }
        }
        if (options.streams == 0 || options.max_columns == 0) {
            throw std::invalid_argument("generator needs at least one stream and one column per chunk");
        }
        if (static_cast<int>(canon.n_k) != static_cast<int>(assembled.n_low() + assembled.n_tail())) {
            throw std::logic_error("canonical layout n_k disagrees with the Filon grid plus tail");
        }

        // ---- constant tables (shared by every pass) ----------------------------------
        std::vector<double> u_nodes(static_cast<size_t>(n_u)), u_weights(static_cast<size_t>(n_u));
        fourier_sto::gauss_legendre(static_cast<usize>(n_u), u_nodes, u_weights);
        // weighted_legendre[L][M][g] = w_g Pbar_L^M(u_g)
        std::vector<double> weighted_legendre(static_cast<size_t>(lmax + 1) * (m_max + 1) * n_u);
        {
            std::vector<double> table(static_cast<size_t>(lmax + 1) * (m_max + 1));
            for (int g = 0; g < n_u; ++g) {
                normalized_legendre(lmax, m_max, u_nodes[static_cast<size_t>(g)], table.data());
                for (int l = 0; l <= lmax; ++l) {
                    for (int m = 0; m <= m_max; ++m) {
                        weighted_legendre[(static_cast<size_t>(l) * (m_max + 1) + m) * n_u + g] =
                            table[static_cast<size_t>(l) * (m_max + 1) + m] * u_weights[static_cast<size_t>(g)];
                    }
                }
            }
        }
        const cudax::DeviceBuf<double> u_nodes_dev  = upload(u_nodes);
        const cudax::DeviceBuf<double> legendre_dev = upload(weighted_legendre);

        const size_t total_values = static_cast<size_t>(canon.total_values());
        cudax::DeviceBuf<f64> payload(total_values);
        fill_nan_kernel<<<blocks_for(total_values), kThreads>>>(payload.data(), total_values);
        CUDAX_CHECK(cudaGetLastError());
        CUDAX_CHECK(cudaDeviceSynchronize());
        const double shared_prepare_ms = since_ms(prepare_start);

        // ---- the low band: the Filon nodes on the blocks' own grids (unchanged numerics) ----
        RowPass low;
        low.k_nodes = assembled.grid.k;
        low.grids.reserve(n_blocks);
        for (size_t block = 0; block < n_blocks; ++block) {
            const RadialGrid& grid = assembled.blocks[block].grid;
            if (grid.nodes.size() != static_cast<size_t>(n_r)) {
                throw std::runtime_error("block radial grid size differs from radial_panels * radial_order");
            }
            low.grids.push_back(&grid);
        }
        low.max_columns = options.max_columns;
        low.streams     = options.streams;
        low.profile     = options.profile;
        low.include_same_center = !options.low_exact_same_center;
        const PassReport low_report = run_pass(plan, assembled, low, payload, u_nodes_dev, legendre_dev, n_u);

        // ---- the tail: the rule's nodes on refined grids, scaled by 1/v_i^2 ----------
        PassReport              tail_report;
        std::vector<RadialGrid> tail_grids;
        if (assembled.tail) {
            const TailRule& rule       = *assembled.tail;
            const double    k_tail_max = rule.k.back();
            if (rule.k.size() > 64) {
                throw std::runtime_error("the tail pass supports at most 64 tail nodes");
            }
            tail_grids.resize(n_blocks);
            {
                // 1,900 grids of 10-30k nodes on C20H42: split over the host threads.
                const size_t             threads = std::max<size_t>(1, std::min<size_t>(fourier_sto::effective_hardware_threads(), n_blocks));
                std::vector<std::thread> pool;
                std::exception_ptr       failure;
                std::mutex               failure_mutex;
                for (size_t t = 0; t < threads; ++t) {
                    pool.emplace_back([&, t] {
                        try {
                            for (size_t block = t; block < n_blocks; block += threads) {
                                tail_grids[block] = tail_radial_grid(assembled.blocks[block], numerical, k_tail_max, options.tail_phase_per_panel);
                            }
                        } catch (...) {
                            const std::lock_guard<std::mutex> lock(failure_mutex);
                            failure = std::current_exception();
                        }
                    });
                }
                for (std::thread& worker : pool) worker.join();
                if (failure) std::rethrow_exception(failure);
            }
            RowPass tail;
            tail.k_nodes = rule.k;
            tail.k_scale.resize(rule.k.size());
            for (size_t i = 0; i < rule.k.size(); ++i) tail.k_scale[i] = 1.0 / (rule.v[i] * rule.v[i]);
            tail.k_row_offset        = static_cast<int>(assembled.n_low());
            tail.include_same_center = options.tail_numeric_same_center;
            tail.max_columns         = options.max_columns;
            tail.streams             = options.streams;
            tail.scratch_budget      = options.tail_scratch_budget_bytes;
            tail.profile             = options.profile;
            tail.fast                = true;
            tail.transform           = options.tail_transform;
            for (const RadialGrid& grid : tail_grids) tail.grids.push_back(&grid);
            tail_report = run_pass(plan, assembled, tail, payload, u_nodes_dev, legendre_dev, n_u);
        }

        if (report != nullptr) {
            report->prepare_ms       = shared_prepare_ms + low_report.prepare_ms;
            report->device_ms        = low_report.device_ms;
            report->bessel_ms        = low_report.bessel_ms;
            report->axial_ms         = low_report.axial_ms;
            report->density_ms       = 0.0; // fused into the projection kernel
            report->projection_ms    = low_report.project_ms;
            report->transform_ms     = low_report.transform_ms;
            report->scatter_ms       = low_report.scatter_ms;
            report->payload_bytes    = payload.size_bytes();
            report->scratch_bytes    = low_report.scratch_bytes;
            report->descriptor_bytes = low_report.descriptor_bytes + legendre_dev.size_bytes();
            report->n_slots          = low_report.n_slots;
            report->n_units          = low_report.n_units;
            report->n_columns        = low_report.n_columns;
            report->max_unit_columns = low_report.max_unit_columns;
            report->max_slot_tables  = low_report.max_slot_tables;
            report->tail_prepare_ms    = tail_report.prepare_ms;
            report->tail_device_ms     = tail_report.device_ms;
            report->tail_bessel_ms     = tail_report.bessel_ms;
            report->tail_axial_ms      = tail_report.axial_ms;
            report->tail_projection_ms = tail_report.project_ms;
            report->tail_transform_ms  = tail_report.transform_ms;
            report->tail_scatter_ms    = tail_report.scatter_ms;
            report->tail_n_r_max       = tail_report.n_r_max;
            report->tail_n_r_total     = tail_report.n_r_total;
            report->tail_scratch_bytes = tail_report.scratch_bytes;
            report->tail_streams       = tail_report.streams;
            report->tail_blocks        = tail_report.blocks;
        }
        return payload;
    }

    namespace {

        /** The samples of every component into payload rows [row_begin, row_begin + n_rows). */
        void upload_exact_rows(cudax::DeviceBuf<f64>& payload, const AssembledCache& assembled, const ExactTailSamples& samples,
                               size_t row_begin, size_t n_rows) {
            const CanonicalLayout& canon = assembled.canonical;
            // One pinned staging copy and async copies on a non-blocking stream: a synchronous pageable
            // cudaMemcpy per component (2870 for caffeine/TZP) queued behind the three-centre pass's
            // transfers and took 38 s instead of 0.3 s while the pass ran.
            cudax::PinnedBuf<f64> staged(samples.values.size());
            std::copy(samples.values.begin(), samples.values.end(), staged.data());
            // The legacy stream waits for the generator's (blocking) streams, as the synchronous copy did,
            // but not for the pass's non-blocking ones.
            CUDAX_CHECK(cudaStreamSynchronize(nullptr));
            cudaStream_t stream = nullptr;
            CUDAX_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            for (size_t index = 0; index < samples.components.size(); ++index) {
                const size_t c        = static_cast<size_t>(samples.components[index]);
                const size_t n_values = static_cast<size_t>(canon.component_n_values[c]);
                const size_t count    = n_rows * n_values;
                if (samples.offsets[index + 1] - samples.offsets[index] != count) {
                    (void)cudaStreamDestroy(stream);
                    throw std::logic_error("exact same-centre samples: component value count mismatch");
                }
                const int64_t base = canon.component_value_offsets[c] + static_cast<int64_t>(row_begin * n_values);
                CUDAX_CHECK(cudaMemcpyAsync(payload.data() + base, staged.data() + samples.offsets[index], count * sizeof(f64),
                                            cudaMemcpyHostToDevice, stream));
            }
            CUDAX_CHECK(cudaStreamSynchronize(stream));
            CUDAX_CHECK(cudaStreamDestroy(stream));
        }

    } // namespace

    void upload_exact_tail_samples(cudax::DeviceBuf<f64>& payload, const AssembledCache& assembled,
                                   const ExactTailSamples& samples) {
        if (!assembled.tail) {
            throw std::invalid_argument("upload_exact_tail_samples: the cache has no tail");
        }
        upload_exact_rows(payload, assembled, samples, assembled.n_low(), assembled.n_tail());
    }

    void upload_exact_low_samples(cudax::DeviceBuf<f64>& payload, const AssembledCache& assembled,
                                  const ExactTailSamples& samples) {
        upload_exact_rows(payload, assembled, samples, 0, assembled.n_low());
    }

} // namespace ft_eri

// The grid pass of the core-matrix build. For every atom, batches of grid points are formed on the
// device, the negligible ones are left out (grid_math.hpp's grid_point), and the rest collect in one
// buffer. Whenever that is full, the orbitals are evaluated there as a column-major (points x
// orbitals) matrix Phi, and each sum over the grid is one DGEMM, (diag(f) Phi)^T Phi: deterministic,
// and the work is a few large matrix products whatever the molecule looks like.

#include "sto_core/gpu_builder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <thrust/copy.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>

#include "sto_core/angular.hpp"
#include "sto_core/builder_internal.hpp"
#include "sto_core/grid_math.hpp"
#include "sto_core/quadrature.hpp"

namespace sto_core {

namespace {

#define CUDA_CHECK(expr)                                                                                        \
    do {                                                                                                        \
        cudaError_t _status = (expr);                                                                           \
        if (_status != cudaSuccess) {                                                                           \
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(_status) + " at " #expr); \
        }                                                                                                       \
    } while (0)

#define CUBLAS_CHECK(expr)                                                                                  \
    do {                                                                                                    \
        cublasStatus_t _status = (expr);                                                                    \
        if (_status != CUBLAS_STATUS_SUCCESS) {                                                             \
            throw std::runtime_error(std::string("cuBLAS error ") + std::to_string(int(_status)) + " at " #expr); \
        }                                                                                                   \
    } while (0)

template <typename T>
struct DeviceBuf {
    T* ptr = nullptr;
    explicit DeviceBuf(size_t count) { CUDA_CHECK(cudaMalloc(&ptr, std::max<size_t>(count, 1) * sizeof(T))); }
    DeviceBuf(const std::vector<T>& host) : DeviceBuf(host.size()) {
        CUDA_CHECK(cudaMemcpy(ptr, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    ~DeviceBuf() {
        if (ptr) cudaFree(ptr);
    }
};

struct CublasHandle {
    cublasHandle_t h = nullptr;
    CublasHandle() { CUBLAS_CHECK(cublasCreate(&h)); }
    ~CublasHandle() {
        if (h) cublasDestroy(h);
    }
};

// Scratch arrays are (item x batch), item * batch + thread, so that a warp's accesses are contiguous.
__global__ void point_kernel(GridInput grid, int home, long long first, int count, int n_directions,
                             const double* __restrict__ r_nodes, const double* __restrict__ r_weights,
                             const double* __restrict__ directions, const double* __restrict__ omega,
                             double* __restrict__ distance, GridPoint* __restrict__ points, char* __restrict__ keep) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    const int shell = static_cast<int>((first + t) / n_directions);
    const int g = static_cast<int>((first + t) % n_directions);
    const double r = r_nodes[shell];
    GridPoint p;
    keep[t] = grid_point(grid, home, r, directions + 3 * g, r_weights[shell] * r * r * omega[g], distance + t, count, p);
    points[t] = p;
}

// blockIdx.y = orbital. `laplacian` may be null. Also splits the points into the factors f of the sums, (5 x ld): w, w v, w x, w y, w z.
__global__ void orbital_kernel(int count, int ld, const OrbitalParams* __restrict__ orbitals, const GridPoint* __restrict__ points,
                               double* __restrict__ phi, double* __restrict__ laplacian, double* __restrict__ factors) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    const GridPoint p = points[t];
    const double value = orbital_value(orbitals[blockIdx.y], p.x, p.y, p.z);
    phi[static_cast<size_t>(blockIdx.y) * ld + t] = value;
    if (laplacian) laplacian[static_cast<size_t>(blockIdx.y) * ld + t] = orbital_laplacian(orbitals[blockIdx.y], value, p.x, p.y, p.z);
    if (blockIdx.y == 0) {
        const double f[5] = {p.w, p.wv, p.w * p.x, p.w * p.y, p.w * p.z};
        for (int k = 0; k < 5; ++k) factors[static_cast<size_t>(k) * ld + t] = f[k];
    }
}

constexpr int kThreads = 128;
int blocks_for(int count) { return (count + kThreads - 1) / kThreads; }

// Collects grid points and adds their contributions to the five sums, or six with x2c (GridSums::VL).
class Accumulator {
public:
    Accumulator(const PlanData& data, int capacity, bool x2c)
        : n_(data.n_orbitals()), capacity_(capacity), x2c_(x2c), orbitals_(orbital_params(data)), points_(capacity),
          phi_(static_cast<size_t>(capacity) * n_), scaled_(static_cast<size_t>(capacity) * n_),
          laplacian_(x2c ? static_cast<size_t>(capacity) * n_ : 0), factors_(5 * static_cast<size_t>(capacity)),
          sums_((x2c ? 6 : 5) * matrix_size()) {
        CUDA_CHECK(cudaMemset(sums_.ptr, 0, (x2c ? 6 : 5) * matrix_size() * sizeof(double)));
        CUBLAS_CHECK(cublasSetMathMode(cublas_.h, CUBLAS_DEFAULT_MATH));
    }

    // Appends the points marked in `keep`.
    void add(const GridPoint* points, const char* keep, int count) {
        if (filled_ + count > capacity_) flush();
        GridPoint* end = thrust::copy_if(thrust::device, points, points + count, keep, points_.ptr + filled_, thrust::identity<char>{});
        filled_ = static_cast<int>(end - points_.ptr);
    }

    GridSums finish() {
        flush();
        GridSums out;
        std::vector<double>* targets[6] = {&out.S, &out.V, &out.D[0], &out.D[1], &out.D[2], &out.VL};
        for (int k = 0; k < (x2c_ ? 6 : 5); ++k) {
            targets[k]->resize(matrix_size());
            CUDA_CHECK(cudaMemcpy(targets[k]->data(), sums_.ptr + k * matrix_size(), matrix_size() * sizeof(double), cudaMemcpyDeviceToHost));
        }
        return out;
    }

private:
    [[nodiscard]] size_t matrix_size() const { return static_cast<size_t>(n_) * n_; }

    void flush() {
        if (filled_ == 0) return;
        const double one = 1.0;
        orbital_kernel<<<dim3(blocks_for(filled_), n_), kThreads>>>(filled_, capacity_, orbitals_.ptr, points_.ptr, phi_.ptr,
                                                                   x2c_ ? laplacian_.ptr : nullptr, factors_.ptr);
        CUDA_CHECK(cudaGetLastError());
        for (int k = 0; k < 5; ++k) {
            CUBLAS_CHECK(cublasDdgmm(cublas_.h, CUBLAS_SIDE_LEFT, filled_, n_, phi_.ptr, capacity_,
                                     factors_.ptr + static_cast<size_t>(k) * capacity_, 1, scaled_.ptr, capacity_));
            CUBLAS_CHECK(cublasDgemm(cublas_.h, CUBLAS_OP_T, CUBLAS_OP_N, n_, n_, filled_, &one, scaled_.ptr, capacity_, phi_.ptr,
                                     capacity_, &one, sums_.ptr + k * matrix_size(), n_));
            // sum_p w V phi_i lap(phi_j) goes to VL[i * n + j], hence the laplacian on the left.
            if (k == 1 && x2c_) {
                CUBLAS_CHECK(cublasDgemm(cublas_.h, CUBLAS_OP_T, CUBLAS_OP_N, n_, n_, filled_, &one, laplacian_.ptr, capacity_, scaled_.ptr,
                                         capacity_, &one, sums_.ptr + 5 * matrix_size(), n_));
            }
        }
        filled_ = 0;
    }

    int n_, capacity_, filled_ = 0;
    bool x2c_;
    CublasHandle cublas_;
    DeviceBuf<OrbitalParams> orbitals_;
    DeviceBuf<GridPoint> points_;
    DeviceBuf<double> phi_, scaled_, laplacian_, factors_, sums_;
};

// Points per accumulator batch: STO_CORE_GPU_BATCH_MB (default 2048) of device memory, at most half
// of what is free.
int batch_points(int n_orbitals, bool x2c) {
    size_t free_bytes = 0, total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    size_t budget = 2048ull << 20;
    if (const char* env = std::getenv("STO_CORE_GPU_BATCH_MB")) budget = std::strtoull(env, nullptr, 10) << 20;
    budget = std::min(budget, free_bytes / 2);
    const size_t per_point = sizeof(GridPoint) + sizeof(double) * ((x2c ? 3 : 2) * static_cast<size_t>(n_orbitals) + 5);
    return static_cast<int>(std::clamp<size_t>(budget / per_point, 1024, 1 << 22));
}

} // namespace

bool cuda_available() {
    int count = 0;
    cudaError_t status = cudaGetDeviceCount(&count);
    return status == cudaSuccess && count > 0;
}

CoreMatrices build_core_matrices_cuda(const PlanData& data, const CoreMatrixOptions& options) {
    const AngularRule angular = lebedev_rule(options.angular_points);
    const int n_directions = static_cast<int>(angular.size());
    const std::vector<ShellBound> shells = shell_bounds(data);
    const DeviceBuf<double> directions(angular.points), omega(angular.weights);
    const DeviceBuf<double> centers(data.center_coordinates), separations(center_separations(data));
    const DeviceBuf<int> elements(data.center_elements);
    const DeviceBuf<ShellBound> bounds(shells);
    const GridInput grid{centers.ptr, elements.ptr, separations.ptr, data.n_centers(),
                         bounds.ptr, static_cast<int>(shells.size()), options.point_tolerance, options.x2c};

    const int capacity = batch_points(data.n_orbitals(), options.x2c);
    Accumulator accumulator(data, capacity, options.x2c);
    const int candidates = std::min(capacity, 1 << 18);
    DeviceBuf<GridPoint> points(candidates);
    DeviceBuf<char> keep(candidates);
    DeviceBuf<double> distance(static_cast<size_t>(data.n_centers()) * candidates);

    for (int home = 0; home < data.n_centers(); ++home) {
        const RadialGrid radial = atom_radial_grid(data, home, options);
        const DeviceBuf<double> r_nodes(radial.nodes), r_weights(radial.weights);
        const long long n_points = static_cast<long long>(radial.nodes.size()) * n_directions;
        for (long long first = 0; first < n_points; first += candidates) {
            const int count = static_cast<int>(std::min<long long>(candidates, n_points - first));
            point_kernel<<<blocks_for(count), kThreads>>>(grid, home, first, count, n_directions, r_nodes.ptr, r_weights.ptr,
                                                          directions.ptr, omega.ptr, distance.ptr, points.ptr, keep.ptr);
            CUDA_CHECK(cudaGetLastError());
            accumulator.add(points.ptr, keep.ptr, count);
        }
    }
    return finish_core_matrices(accumulator.finish(), data, options);
}

} // namespace sto_core

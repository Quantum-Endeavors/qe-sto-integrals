// CUDA path of the core-matrix build: the same quadrature as builder.cpp (Becke
// partition, per-atom radial x angular product grids, exact same-center
// overwrite), restructured so the GPU does dense linear algebra instead of
// atomics. Only compiled when a CUDA toolkit is detected (see CMakeLists.txt's
// check_language(CUDA)) -- gpu_builder_stub.cpp links in otherwise.
//
// Per batch of grid points (all on the device):
//
//   1. point_kernel   -- forms each point from the shared radial/angular
//                        factors, its Becke-partitioned weight w and nuclear
//                        potential v (no host-side grid or Becke pass).
//   2. orbital_kernel -- writes Phi, w*Phi, w*v*Phi and Lap(Phi) as column-
//                        major (points x orbitals) matrices.
//   3. three DGEMMs   -- S += (wPhi)^T Phi, V += (wvPhi)^T Phi,
//                        T_raw += (wPhi)^T Lap.
//
// The previous version ran one thread per point with 3*N^2 double atomicAdds
// per point into S/T/V (3.3e11 contended atomics for 12-atom benzene, N=150)
// from fixed kMaxOrbitals-sized per-thread arrays; the matrix form is the same
// sum, deterministic, and has no orbital-count ceiling. The orbital kernel also
// drops acos/atan2/lgamma/pow: angles come from coordinate ratios and
// recurrences, and each orbital's Y_lm normalization is precomputed on the host
// with spherical_harmonics.cpp's exact formula.

#include "sto_core/gpu_builder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "sto_core/becke.hpp"
#include "sto_core/builder_internal.hpp"
#include "sto_core/quadrature.hpp"
#include "sto_core/two_center.hpp"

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

// Per-orbital constants, one struct per orbital (read uniformly by a whole
// block in orbital_kernel, since blockIdx.y is the orbital).
struct OrbitalParams {
    double cx, cy, cz;  // center
    double alpha;
    double norm;        // radial normalization (PlanData::orbital_norms)
    double ylm_coef;    // sqrt((2l+1)/4pi (l-|m|)!/(l+|m|)!) * (m == 0 ? 1 : sqrt2 (-1)^|m|)
    int n, l, abs_m, m_sign;  // m_sign: +1 cos(|m| phi), -1 sin(|m| phi), 0 for m == 0
};

double log_factorial(int n) {
    double result = 0.0;
    for (int i = 2; i <= n; ++i) result += std::log(static_cast<double>(i));
    return result;
}

std::vector<OrbitalParams> orbital_params(const PlanData& data) {
    std::vector<OrbitalParams> out(data.n_orbitals());
    for (int i = 0; i < data.n_orbitals(); ++i) {
        OrbitalParams& o = out[i];
        int c = data.orbital_center_rows[i];
        o.cx = data.center_coordinates[3 * c + 0];
        o.cy = data.center_coordinates[3 * c + 1];
        o.cz = data.center_coordinates[3 * c + 2];
        o.alpha = data.orbital_alphas[i];
        o.norm = data.orbital_norms[i];
        o.n = data.orbital_n[i];
        o.l = data.orbital_l[i];
        int m = data.orbital_m[i];
        o.abs_m = m < 0 ? -m : m;
        o.m_sign = m > 0 ? 1 : (m < 0 ? -1 : 0);
        // Identical expression to spherical_harmonics.cpp's complex_spherical_harmonic
        // norm and real_spherical_harmonic's sqrt2 * (-1)^|m| factor.
        double coef = std::sqrt((2.0 * o.l + 1.0) / (4.0 * std::numbers::pi)
                                * std::exp(log_factorial(o.l - o.abs_m) - log_factorial(o.l + o.abs_m)));
        if (m != 0) coef *= std::numbers::sqrt2 * ((o.abs_m % 2 == 0) ? 1.0 : -1.0);
        o.ylm_coef = coef;
    }
    return out;
}

// Associated Legendre P_l^m(x), m >= 0, with the Condon-Shortley phase --
// the same recurrence as spherical_harmonics.cpp's associated_legendre.
__device__ double associated_legendre(int l, int m, double x) {
    double p_mm = 1.0;
    if (m > 0) {
        double somx2 = sqrt((1.0 - x) * (1.0 + x));
        double fact = 1.0;
        for (int i = 1; i <= m; ++i) {
            p_mm *= -fact * somx2;
            fact += 2.0;
        }
    }
    if (l == m) return p_mm;
    double p_mm1 = x * (2.0 * m + 1.0) * p_mm;
    if (l == m + 1) return p_mm1;
    double p_prev = p_mm;
    double p_curr = p_mm1;
    for (int ll = m + 2; ll <= l; ++ll) {
        double p_next = ((2.0 * ll - 1.0) * x * p_curr - (ll + m - 1.0) * p_prev) / (ll - m);
        p_prev = p_curr;
        p_curr = p_next;
    }
    return p_curr;
}

// One thread per point of the current batch. Point idx (within its atom's grid)
// is radial node a = idx / n_dir, direction g = idx % n_dir -- build_atomic_grid's
// ordering. Writes the point, its total weight w = r_w * r^2 * omega * becke and
// w * v_ne(point). dist is scratch, (n_centers x batch) so reads are coalesced.
__global__ void point_kernel(
    long long first, int count, int n_dir,
    const double* __restrict__ r_nodes, const double* __restrict__ r_weights,
    const double* __restrict__ directions, const double* __restrict__ omega,
    int home, const double* __restrict__ centers, const int* __restrict__ elements,
    const double* __restrict__ separations, int n_centers, int becke_iterations,
    double* __restrict__ points, double* __restrict__ w_out, double* __restrict__ wv_out,
    double* __restrict__ dist
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    long long idx = first + t;
    int a = static_cast<int>(idx / n_dir);
    int g = static_cast<int>(idx % n_dir);

    double r = r_nodes[a];
    double px = centers[3 * home + 0] + r * directions[3 * g + 0];
    double py = centers[3 * home + 1] + r * directions[3 * g + 1];
    double pz = centers[3 * home + 2] + r * directions[3 * g + 2];
    double weight = r_weights[a] * r * r * omega[g];

    double coulomb = 0.0;
    for (int c = 0; c < n_centers; ++c) {
        double dx = px - centers[3 * c + 0];
        double dy = py - centers[3 * c + 1];
        double dz = pz - centers[3 * c + 2];
        double d = sqrt(dx * dx + dy * dy + dz * dz);
        dist[static_cast<size_t>(c) * count + t] = d;
        if (d > 0.0) coulomb -= elements[c] / d;
    }

    // Becke partition, same arithmetic as becke.cpp's becke_weight_for_center.
    double becke = 1.0;
    if (n_centers > 1) {
        double total = 0.0, home_cell = 0.0;
        for (int i = 0; i < n_centers; ++i) {
            double ri = dist[static_cast<size_t>(i) * count + t];
            double product = 1.0;
            for (int j = 0; j < n_centers; ++j) {
                if (i == j) continue;
                double mu = (ri - dist[static_cast<size_t>(j) * count + t]) / separations[i * n_centers + j];
                mu = fmax(-1.0, fmin(1.0, mu));
                for (int it = 0; it < becke_iterations; ++it) mu = 0.5 * (3.0 * mu - mu * mu * mu);
                product *= 0.5 * (1.0 - mu);
            }
            total += product;
            if (i == home) home_cell = product;
        }
        becke = home_cell / total;
    }
    weight *= becke;

    points[3 * t + 0] = px;
    points[3 * t + 1] = py;
    points[3 * t + 2] = pz;
    w_out[t] = weight;
    wv_out[t] = weight * coulomb;
}

// blockIdx.y = orbital, threads along points: column-major (count x n_orbitals)
// outputs with leading dimension ld, so every warp's stores are contiguous.
__global__ void orbital_kernel(
    int count, int ld, const OrbitalParams* __restrict__ orbitals,
    const double* __restrict__ points, const double* __restrict__ w, const double* __restrict__ wv,
    double* __restrict__ phi_out, double* __restrict__ wphi_out, double* __restrict__ wvphi_out,
    double* __restrict__ lap_out
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    const OrbitalParams o = orbitals[blockIdx.y];

    double dx = points[3 * t + 0] - o.cx;
    double dy = points[3 * t + 1] - o.cy;
    double dz = points[3 * t + 2] - o.cz;
    double r = sqrt(dx * dx + dy * dy + dz * dz);

    // cos(theta) and the unit vector of phi, matching builder.cpp's conventions:
    // r == 0 -> theta = phi = 0; on the z axis atan2(0, 0) = 0 -> phi = 0.
    double x = 1.0, c1 = 1.0, s1 = 0.0;
    if (r > 0.0) {
        x = fmax(-1.0, fmin(1.0, dz / r));
        double rho = sqrt(dx * dx + dy * dy);
        if (rho > 0.0) {
            c1 = dx / rho;
            s1 = dy / rho;
        }
    }
    double angular = 1.0;  // cos(|m| phi) or sin(|m| phi)
    if (o.m_sign != 0) {
        double cm = 1.0, sm = 0.0;
        for (int k = 0; k < o.abs_m; ++k) {
            double cn = cm * c1 - sm * s1;
            sm = sm * c1 + cm * s1;
            cm = cn;
        }
        angular = o.m_sign > 0 ? cm : sm;
    }
    double y_lm = o.ylm_coef * associated_legendre(o.l, o.abs_m, x) * angular;

    double exp_term = exp(-o.alpha * r);
    double r_pow = 1.0;  // r^(n-1)
    for (int k = 1; k < o.n; ++k) r_pow *= r;
    double r_pow_m2;     // r^(n-3), as pow() would give it (inf/1 at r == 0 for n < 3 / n == 3)
    if (o.n >= 3) {
        r_pow_m2 = 1.0;
        for (int k = 3; k < o.n; ++k) r_pow_m2 *= r;
    } else {
        r_pow_m2 = r > 0.0 ? r_pow / (r * r) : pow(r, double(o.n - 3));
    }

    double p_pow = double(o.n - 1);
    double bracket = p_pow * (p_pow + 1.0) - o.l * (o.l + 1.0) - 2.0 * o.alpha * (p_pow + 1.0) * r
                     + o.alpha * o.alpha * r * r;

    double value = o.norm * r_pow * exp_term * y_lm;
    double lap = o.norm * exp_term * r_pow_m2 * bracket * y_lm;

    size_t at = static_cast<size_t>(blockIdx.y) * ld + t;
    phi_out[at] = value;
    wphi_out[at] = w[t] * value;
    wvphi_out[at] = wv[t] * value;
    lap_out[at] = lap;
}

// out = x_axis(point) * wphi, column-major like orbital_kernel's outputs -- the
// left operand of the dipole DGEMMs, D_k += (x_k w Phi)^T Phi.
__global__ void coordinate_scale_kernel(int count, int ld, int axis, const double* __restrict__ points,
                                        const double* __restrict__ wphi, double* __restrict__ out) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    size_t at = static_cast<size_t>(blockIdx.y) * ld + t;
    out[at] = points[3 * t + axis] * wphi[at];
}

// Points per batch: four (points x N) matrices plus the per-point scratch
// (n_centers distances, point, w, wv) within budget_bytes.
int batch_points(int n, int n_centers, size_t budget_bytes, long long n_grid_points) {
    size_t per_point = sizeof(double) * (4 * static_cast<size_t>(n) + n_centers + 5);
    long long p = static_cast<long long>(budget_bytes / per_point);
    p = std::min<long long>(p, n_grid_points);
    p = std::max<long long>(p, 256);
    return static_cast<int>(p);
}

} // namespace

bool cuda_available() {
    int count = 0;
    cudaError_t status = cudaGetDeviceCount(&count);
    return status == cudaSuccess && count > 0;
}

CoreMatrices build_core_matrices_cuda(const PlanData& data, const CoreMatrixOptions& options) {
    const int n = data.n_orbitals();
    const int n_centers = data.n_centers();
    const size_t nn = static_cast<size_t>(n) * n;

    double r_max = molecule_r_max(data, options);
    BeckeContext becke_ctx = build_becke_context(data.center_coordinates, n_centers);

    // The radial and angular factors are the same for every atom (one r_max for
    // the molecule) -- uploaded once; point_kernel forms the points.
    std::vector<double> r_nodes, r_weights, directions, omega;
    radial_grid(r_max, options.radial_panels, options.radial_order, molecule_alpha_max(data), r_nodes, r_weights);
    angular_grid(options.angular_n_u, options.angular_n_phi, directions, omega);
    const int n_dir = static_cast<int>(omega.size());
    const long long n_grid_points = static_cast<long long>(r_nodes.size()) * n_dir;

    DeviceBuf<double> d_r_nodes(r_nodes), d_r_weights(r_weights), d_directions(directions), d_omega(omega);
    DeviceBuf<double> d_centers(data.center_coordinates);
    DeviceBuf<int> d_elements(data.center_elements);
    DeviceBuf<double> d_separations(becke_ctx.separations);
    DeviceBuf<OrbitalParams> d_orbitals(orbital_params(data));

    // Memory budget for one batch: STO_CORE_GPU_BATCH_MB (default 2048), capped
    // at half of the device's currently free memory.
    size_t free_bytes = 0, total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    size_t budget = 2048ull << 20;
    if (const char* env = std::getenv("STO_CORE_GPU_BATCH_MB")) budget = std::strtoull(env, nullptr, 10) << 20;
    budget = std::min(budget, free_bytes / 2);
    const int ld = batch_points(n, n_centers, budget, n_grid_points);

    DeviceBuf<double> d_points(3 * static_cast<size_t>(ld)), d_w(ld), d_wv(ld);
    DeviceBuf<double> d_dist(static_cast<size_t>(n_centers) * ld);
    DeviceBuf<double> d_phi(static_cast<size_t>(ld) * n), d_wphi(static_cast<size_t>(ld) * n);
    DeviceBuf<double> d_wvphi(static_cast<size_t>(ld) * n), d_lap(static_cast<size_t>(ld) * n);
    DeviceBuf<double> d_S(nn), d_T(nn), d_V(nn), d_Dx(nn), d_Dy(nn), d_Dz(nn);
    double* d_D[3] = {d_Dx.ptr, d_Dy.ptr, d_Dz.ptr};
    for (double* m : {d_S.ptr, d_T.ptr, d_V.ptr, d_Dx.ptr, d_Dy.ptr, d_Dz.ptr}) {
        CUDA_CHECK(cudaMemset(m, 0, nn * sizeof(double)));
    }

    CublasHandle cublas;
    CUBLAS_CHECK(cublasSetMathMode(cublas.h, CUBLAS_DEFAULT_MATH));
    const double one = 1.0;
    constexpr int kThreads = 128;

    for (int home = 0; home < n_centers; ++home) {
        for (long long first = 0; first < n_grid_points; first += ld) {
            int count = static_cast<int>(std::min<long long>(ld, n_grid_points - first));
            int blocks = (count + kThreads - 1) / kThreads;
            point_kernel<<<blocks, kThreads>>>(
                first, count, n_dir, d_r_nodes.ptr, d_r_weights.ptr, d_directions.ptr, d_omega.ptr,
                home, d_centers.ptr, d_elements.ptr, d_separations.ptr, n_centers, options.becke_iterations,
                d_points.ptr, d_w.ptr, d_wv.ptr, d_dist.ptr
            );
            CUDA_CHECK(cudaGetLastError());
            orbital_kernel<<<dim3(blocks, n), kThreads>>>(
                count, ld, d_orbitals.ptr, d_points.ptr, d_w.ptr, d_wv.ptr,
                d_phi.ptr, d_wphi.ptr, d_wvphi.ptr, d_lap.ptr
            );
            CUDA_CHECK(cudaGetLastError());
            // Column-major (count x n) operands; C[mu, nu] += sum_p A[p, mu] B[p, nu].
            CUBLAS_CHECK(cublasDgemm(cublas.h, CUBLAS_OP_T, CUBLAS_OP_N, n, n, count, &one,
                                     d_wphi.ptr, ld, d_phi.ptr, ld, &one, d_S.ptr, n));
            CUBLAS_CHECK(cublasDgemm(cublas.h, CUBLAS_OP_T, CUBLAS_OP_N, n, n, count, &one,
                                     d_wvphi.ptr, ld, d_phi.ptr, ld, &one, d_V.ptr, n));
            CUBLAS_CHECK(cublasDgemm(cublas.h, CUBLAS_OP_T, CUBLAS_OP_N, n, n, count, &one,
                                     d_wphi.ptr, ld, d_lap.ptr, ld, &one, d_T.ptr, n));
            // Dipole integrals: w*v*Phi has been consumed (same stream), so its buffer
            // holds x_k * w * Phi for each axis in turn.
            for (int axis = 0; axis < 3; ++axis) {
                coordinate_scale_kernel<<<dim3(blocks, n), kThreads>>>(count, ld, axis, d_points.ptr, d_wphi.ptr, d_wvphi.ptr);
                CUDA_CHECK(cudaGetLastError());
                CUBLAS_CHECK(cublasDgemm(cublas.h, CUBLAS_OP_T, CUBLAS_OP_N, n, n, count, &one,
                                         d_wvphi.ptr, ld, d_phi.ptr, ld, &one, d_D[axis], n));
            }
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<double> S(nn), T_raw(nn), V(nn);
    CUDA_CHECK(cudaMemcpy(S.data(), d_S.ptr, nn * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(T_raw.data(), d_T.ptr, nn * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(V.data(), d_V.ptr, nn * sizeof(double), cudaMemcpyDeviceToHost));
    std::vector<double> D[3] = {std::vector<double>(nn), std::vector<double>(nn), std::vector<double>(nn)};
    for (int k = 0; k < 3; ++k) {
        CUDA_CHECK(cudaMemcpy(D[k].data(), d_D[k], nn * sizeof(double), cudaMemcpyDeviceToHost));
    }

    // cuBLAS wrote column-major, i.e. the transpose of builder.cpp's row-major
    // layout -- irrelevant here, since every matrix is symmetrized below exactly
    // as builder.cpp does it (T only symmetric analytically: average both orders).
    std::vector<double> S_sym(nn), V_sym(nn), T_sym(nn);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            size_t a = static_cast<size_t>(i) * n + j;
            size_t b = static_cast<size_t>(j) * n + i;
            S_sym[a] = 0.5 * (S[a] + S[b]);
            V_sym[a] = 0.5 * (V[a] + V[b]);
            T_sym[a] = -0.25 * (T_raw[a] + T_raw[b]);
        }
    }

    std::vector<double> S_quad = S_sym;
    apply_same_center_corrections(S_sym, T_sym, data);
    apply_two_center_overlap_kinetic(S_sym, T_sym, data);

    CoreMatrices result;
    result.n = n;
    result.r_max = r_max;
    finish_dipole_matrices(D, S_quad, S_sym, data, result);
    result.S = std::move(S_sym);
    result.T = std::move(T_sym);
    result.V_ne = std::move(V_sym);
    result.H_core.resize(nn);
    for (size_t i = 0; i < nn; ++i) result.H_core[i] = result.T[i] + result.V_ne[i];
    return result;
}

} // namespace sto_core

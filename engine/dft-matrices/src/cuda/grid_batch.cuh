#pragma once

/* What the grid code on the GPU shares: basis functions on batches of grid points, and cuBLAS. */

#include "cudax/check.cuh"
#include "cudax/device_buf.cuh"
#include "sto_dft/basis.hpp"
#include "sto_dft/grid.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <memory>
#include <span>
#include <stdexcept>
#include <string>

namespace sto_dft::gpu {

    inline constexpr usize kBatch = 8192; // points

    inline unsigned blocks(u64 work, u64 per_block) { return static_cast<unsigned>((work + per_block - 1) / per_block); }

    __device__ inline u64 thread_number() { return static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x; }

    /** out: 4 x points x active: values, then gradients. */
    static __global__ void k_batch_basis(BasisView basis, const f64* __restrict__ points, u64 count, const i32* __restrict__ active, u64 k,
                                         f64* __restrict__ out) {
        const u64 t = thread_number(), size = count * k;
        if (t >= size) return;
        const f64*          r = points + 3 * (t / k);
        const ValueGradient v = evaluate(basis, active[t % k], r[0], r[1], r[2]);
        out[t]                = v.v;
        out[size + t]         = v.x;
        out[2 * size + t]     = v.y;
        out[3 * size + t]     = v.z;
    }

    /** The rows `active` of a matrix with `columns` columns. */
    static __global__ void k_gather_rows(const f64* __restrict__ matrix, u64 columns, const i32* __restrict__ active, u64 k,
                                         f64* __restrict__ out) {
        const u64 t = thread_number();
        if (t < k * columns) out[t] = matrix[active[t / columns] * columns + t % columns];
    }

    /** The rows and columns `active` of an n x n matrix. */
    static __global__ void k_gather_block(const f64* __restrict__ matrix, u64 n, const i32* __restrict__ active, u64 k,
                                          f64* __restrict__ out) {
        const u64 t = thread_number();
        if (t < k * k) out[t] = matrix[active[t / k] * n + active[t % k]];
    }

    inline void check_blas(cublasStatus_t status, const char* what) {
        if (status != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error(std::string{"cuBLAS error "} + std::to_string(static_cast<int>(status)) + " from " + what);
    }

    /** cuBLAS on one stream, for row-major matrices. */
    class Blas {
      public:
        explicit Blas(cudaStream_t stream) {
            check_blas(cublasCreate(&handle_), "cublasCreate");
            check_blas(cublasSetStream(handle_, stream), "cublasSetStream");
        }
        ~Blas() { (void)cublasDestroy(handle_); }
        Blas(const Blas&)            = delete;
        Blas& operator=(const Blas&) = delete;

        [[nodiscard]] cublasHandle_t get() const noexcept { return handle_; }

        /** C (rows x columns) = op(A) op(B) + keep C. cuBLAS is column-major: it computes C^T = op(B)^T op(A)^T. */
        void multiply(bool transpose_a, bool transpose_b, usize rows, usize columns, usize inner, const f64* a, usize lda, const f64* b,
                      usize ldb, f64 keep, f64* c, usize ldc) {
            const f64 one = 1.0;
            check_blas(cublasDgemm(handle_, transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N, transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N,
                                   static_cast<int>(columns), static_cast<int>(rows), static_cast<int>(inner), &one, b,
                                   static_cast<int>(ldb), a, static_cast<int>(lda), &keep, c, static_cast<int>(ldc)),
                       "dgemm");
        }

        /** out[column] = the sum of each column of a (rows x columns); `ones`: at least `rows` of them. */
        void sum_rows(usize rows, usize columns, const f64* a, const f64* ones, f64* out) { sum(CUBLAS_OP_N, rows, columns, a, ones, out); }
        /** out[row] = the sum of each row; `ones`: at least `columns`. */
        void sum_columns(usize rows, usize columns, const f64* a, const f64* ones, f64* out) { sum(CUBLAS_OP_T, rows, columns, a, ones, out); }

      private:
        void sum(cublasOperation_t op, usize rows, usize columns, const f64* a, const f64* ones, f64* out) {
            const f64 one = 1.0, zero = 0.0;
            check_blas(cublasDgemv(handle_, op, static_cast<int>(columns), static_cast<int>(rows), &one, a, static_cast<int>(columns), ones,
                                   1, &zero, out, 1),
                       "dgemv");
        }

        cublasHandle_t handle_ = nullptr;
    };

    template<typename T>
    cudax::DeviceBuf<T> upload(std::span<const T> host) {
        cudax::DeviceBuf<T> device(host.size());
        device.copy_from_host(host);
        return device;
    }
    template<typename T>
    cudax::DeviceBuf<T> upload(const vec<T>& host) {
        return upload(std::span<const T>{host});
    }
    template<typename T>
    vec<T> download(const cudax::DeviceBuf<T>& device) {
        vec<T> host(device.size());
        device.copy_to_host(host);
        return host;
    }

    class DeviceBasis {
      public:
        explicit DeviceBasis(const Basis& basis) :
            view_(basis.view()), centers_(upload(basis.centers)), zeta_(upload(basis.zeta)), norm_(upload(basis.norm)),
            exponent_(upload(basis.exponent)), weight_(upload(basis.weight)), atom_(upload(basis.atom)), quantum_(upload(basis.quantum)),
            primitive_(upload(basis.primitive)) {
            view_.centers   = centers_.data();
            view_.zeta      = zeta_.data();
            view_.norm      = norm_.data();
            view_.exponent  = exponent_.data();
            view_.weight    = weight_.data();
            view_.atom      = atom_.data();
            view_.quantum   = quantum_.data();
            view_.primitive = primitive_.data();
        }
        [[nodiscard]] const BasisView& view() const noexcept { return view_; }

      private:
        BasisView             view_;
        cudax::DeviceBuf<f64> centers_, zeta_, norm_, exponent_, weight_;
        cudax::DeviceBuf<i32> atom_, quantum_, primitive_;
    };

    /** The points of one grid and which functions reach them. */
    struct DeviceGrid {
        std::shared_ptr<const Grid> owner;
        const Grid&                 grid;
        BatchPlan                   plan;
        cudax::DeviceBuf<f64>       points, weights;
        cudax::DeviceBuf<i32>       active;

        DeviceGrid(std::shared_ptr<const Grid> g, const Basis& basis, std::span<const f64> cutoff) :
            owner(std::move(g)), grid(*owner), plan(plan_batches(grid, basis, cutoff, kBatch)), points(upload(grid.points)),
            weights(upload(grid.weights)), active(upload(plan.active)) { }

        [[nodiscard]] usize      size() const noexcept { return grid.size(); }
        [[nodiscard]] const i32* functions(usize b) const noexcept { return active.data() + plan.active_offset[b]; }

        void evaluate_basis(const DeviceBasis& basis, usize b, cudaStream_t stream, f64* out) const {
            const u64 count = plan.points(b), k = plan.functions(b);
            k_batch_basis<<<blocks(count * k, 256), 256, 0, stream>>>(basis.view(), points.data() + 3 * plan.start[b], count, functions(b), k, out);
            CUDAX_CHECK(cudaGetLastError());
        }
    };

} // namespace sto_dft::gpu

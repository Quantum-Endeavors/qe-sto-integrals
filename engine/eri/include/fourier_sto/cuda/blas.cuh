#pragma once

/*
 * RAII cuBLAS handle and the contraction's one GEMM family, C(m x n) += alpha * A^T B with
 * column-major A (k x m) and B (k x n). (cuBLAS headers are plain C and compile
 * under host compilers.)
 */

#include "types.hpp"

#include <cublas_v2.h>

#include <stdexcept>
#include <string>

namespace fourier_sto::cuda {

    inline void check_cublas(cublasStatus_t status, const char* expression) {
        if (status != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error(std::string{"cuBLAS error "}
                                     + cublasGetStatusName(status) + " from " + expression);
        }
    }

#define ERI_CUBLAS_CHECK(expression) ::fourier_sto::cuda::check_cublas((expression), #expression)

    class CublasHandle {
      public:
        explicit CublasHandle(cudaStream_t stream);
        ~CublasHandle();

        CublasHandle(const CublasHandle&)            = delete;
        CublasHandle& operator=(const CublasHandle&) = delete;

        [[nodiscard]] cublasHandle_t get() const noexcept {
            return blas_;
        }

      private:
        cublasHandle_t blas_ = nullptr;
    };

    struct GemmShape {
        usize m, n, k, ld_ab, ld_c;
    };

    /** C += alpha A^T B on `stream`. */
    void accumulate_gemm(CublasHandle& handle, const GemmShape& shape, f64 alpha, const f64* a, const f64* b, f64* c,
                         cudaStream_t stream);

} // namespace fourier_sto::cuda

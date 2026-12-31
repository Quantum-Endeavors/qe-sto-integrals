#include "fourier_sto/cuda/blas.cuh"

#include <limits>

namespace fourier_sto::cuda {

    namespace {

        [[nodiscard]] int checked_int(usize value, const char* what) {
            if (value > static_cast<usize>(std::numeric_limits<int>::max())) {
                throw std::runtime_error(std::string{what} + " exceeds the cuBLAS int range");
            }
            return static_cast<int>(value);
        }

    } // namespace

    CublasHandle::CublasHandle(cudaStream_t stream) {
        ERI_CUBLAS_CHECK(cublasCreate(&blas_));
        ERI_CUBLAS_CHECK(cublasSetStream(blas_, stream));
    }

    CublasHandle::~CublasHandle() {
        if (blas_ != nullptr) {
            (void)cublasDestroy(blas_);
        }
    }

    void accumulate_gemm(CublasHandle& handle, const GemmShape& shape, f64 alpha, const f64* a, const f64* b, f64* c,
                         cudaStream_t stream) {
        const f64 beta = 1.0;
        const int ld   = checked_int(shape.ld_ab, "GEMM leading dimension");
        ERI_CUBLAS_CHECK(cublasSetStream(handle.get(), stream));
        ERI_CUBLAS_CHECK(cublasDgemm(handle.get(), CUBLAS_OP_T, CUBLAS_OP_N, checked_int(shape.m, "m"),
                                     checked_int(shape.n, "n"), checked_int(shape.k, "k"), &alpha, a, ld, b, ld, &beta,
                                     c, checked_int(shape.ld_c, "ldc")));
    }

} // namespace fourier_sto::cuda

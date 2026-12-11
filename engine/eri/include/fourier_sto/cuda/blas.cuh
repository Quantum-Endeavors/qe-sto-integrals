#pragma once

/*
 * RAII cuBLAS/cuBLASLt handles and a shape-keyed FP64 matmul plan cache,
 * held directly as CudaContraction members (cuBLAS headers are plain C and
 * compile under host compilers).
 *
 * Every contraction GEMM is the one shape family C(m x n, ldc) = alpha *
 * A^T B + beta * C with column-major A (k x m, lda) and B (k x n, ldb), in
 * pure FP64 (inputs, output, accumulation — never reduced precision). For
 * each distinct MatmulKey the cache queries cuBLASLt heuristics, benchmarks
 * the returned algorithms plus plain cublasDgemm with CUDA events on real
 * operands into a scratch output, and keeps the fastest choice; Dgemm also
 * serves as the fallback when no Lt algorithm is returned. On sm_80 the
 * same selection naturally lands on DMMA-backed kernels; nothing here is
 * architecture-specific.
 */

#include "cudax/device_buf.cuh"
#include "types.hpp"

#include <cublasLt.h>
#include <cublas_v2.h>

#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace fourier_sto::cuda {

    inline void check_cublas(cublasStatus_t status, const char* expression) {
        if (status != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error(std::string{"cuBLAS error "}
                                     + cublasGetStatusName(status) + " from " + expression);
        }
    }

#define ERI_CUBLAS_CHECK(expression) ::fourier_sto::cuda::check_cublas((expression), #expression)

    class CublasHandles {
      public:
        explicit CublasHandles(cudaStream_t stream);
        ~CublasHandles();

        CublasHandles(const CublasHandles&)            = delete;
        CublasHandles& operator=(const CublasHandles&) = delete;

        [[nodiscard]] cublasHandle_t blas() const noexcept {
            return blas_;
        }
        [[nodiscard]] cublasLtHandle_t lt() const noexcept {
            return lt_;
        }

      private:
        cublasHandle_t   blas_ = nullptr;
        cublasLtHandle_t lt_   = nullptr;
    };

    struct MatmulKey {
        usize m, n, k, lda, ldb, ldc;

        [[nodiscard]] bool operator<(const MatmulKey& other) const noexcept {
            const auto tie = [](const MatmulKey& key) {
                return std::tuple{key.m, key.n, key.k, key.lda, key.ldb, key.ldc};
            };
            return tie(*this) < tie(other);
        }
    };

    class MatmulPlanCache {
      public:
        /** `slots` independent Lt workspaces let prepared GEMMs run concurrently on that many streams. */
        explicit MatmulPlanCache(usize workspace_bytes, usize slots = 1);
        ~MatmulPlanCache();

        MatmulPlanCache(const MatmulPlanCache&)            = delete;
        MatmulPlanCache& operator=(const MatmulPlanCache&) = delete;

        /**
         * Cache the algorithm choice for one shape. With `search` the cuBLASLt
         * heuristics and plain Dgemm are benchmarked on the given (read-only)
         * operands into a scratch output and the fastest is kept; without it
         * the shape simply runs cublasDgemm (no descriptors, no timing — the
         * search costs 0.6-1.6 s per archive, which a single contraction never
         * recovers: measured Lt gains were 1-8 % of a GEMM stage worth ~0.5 s
         * on caffeine). Idempotent.
         */
        void prepare(CublasHandles& handles, const MatmulKey& key, const f64* a, const f64* b,
                     f64* c_scratch, cudaStream_t stream, bool search = true);

        /**
         * Run one prepared GEMM on `stream` with workspace `slot`; prepare()
         * must have seen the key. Calls sharing a slot must be stream-ordered.
         */
        void execute(CublasHandles& handles, const MatmulKey& key, f64 alpha, const f64* a,
                     const f64* b, f64 beta, f64* c, cudaStream_t stream, usize slot = 0);

        [[nodiscard]] usize workspace_bytes() const noexcept {
            usize total = 0;
            for (const auto& workspace : workspaces_) total += workspace.size_bytes();
            return total;
        }
        /** One human-readable line per cached shape, for reports. */
        [[nodiscard]] std::vector<std::string> descriptions() const;

      private:
        struct Choice {
            bool                 use_lt = false;
            cublasLtMatmulAlgo_t algo{};
            int                  heuristic_index = -1;
            f64                  lt_ms           = 0.0;
            f64                  dgemm_ms        = 0.0;

            cublasLtMatmulDesc_t   operation = nullptr;
            cublasLtMatrixLayout_t layout_a  = nullptr;
            cublasLtMatrixLayout_t layout_b  = nullptr;
            cublasLtMatrixLayout_t layout_c  = nullptr;
        };

        void run_lt(CublasHandles& handles, const Choice& choice, f64 alpha, const f64* a,
                    const f64* b, f64 beta, f64* c, cudaStream_t stream, usize slot);

        std::map<MatmulKey, Choice>       choices_;
        std::vector<cudax::DeviceBuf<u8>> workspaces_;
    };

} // namespace fourier_sto::cuda

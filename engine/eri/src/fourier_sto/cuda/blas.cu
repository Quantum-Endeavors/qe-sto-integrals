#include "fourier_sto/cuda/blas.cuh"

#include "cudax/check.cuh"

#include <algorithm>
#include <limits>
#include <tuple>

namespace fourier_sto::cuda {

    namespace {

        [[nodiscard]] int checked_int(usize value, const char* what) {
            if (value > static_cast<usize>(std::numeric_limits<int>::max())) {
                throw std::runtime_error(std::string{what} + " exceeds the cuBLAS int range");
            }
            return static_cast<int>(value);
        }

        /** Median-of-5 event timing of one launch closure. */
        template<typename Launch>
        [[nodiscard]] f64 time_ms(Launch&& launch, cudaStream_t stream) {
            cudaEvent_t begin = nullptr;
            cudaEvent_t end   = nullptr;
            CUDAX_CHECK(cudaEventCreate(&begin));
            CUDAX_CHECK(cudaEventCreate(&end));

            launch(); // warm up
            f64 samples[5];
            for (f64& sample : samples) {
                CUDAX_CHECK(cudaEventRecord(begin, stream));
                launch();
                CUDAX_CHECK(cudaEventRecord(end, stream));
                CUDAX_CHECK(cudaEventSynchronize(end));
                float elapsed = 0.0F;
                CUDAX_CHECK(cudaEventElapsedTime(&elapsed, begin, end));
                sample = elapsed;
            }
            std::sort(std::begin(samples), std::end(samples));
            CUDAX_CHECK(cudaEventDestroy(begin));
            CUDAX_CHECK(cudaEventDestroy(end));
            return samples[2];
        }

    } // namespace

    CublasHandles::CublasHandles(cudaStream_t stream) {
        ERI_CUBLAS_CHECK(cublasCreate(&blas_));
        ERI_CUBLAS_CHECK(cublasSetStream(blas_, stream));
        ERI_CUBLAS_CHECK(cublasLtCreate(&lt_));
    }

    CublasHandles::~CublasHandles() {
        if (lt_ != nullptr) {
            (void)cublasLtDestroy(lt_);
        }
        if (blas_ != nullptr) {
            (void)cublasDestroy(blas_);
        }
    }

    MatmulPlanCache::MatmulPlanCache(usize workspace_bytes, usize slots) {
        for (usize slot = 0; slot < std::max<usize>(1, slots); ++slot) {
            workspaces_.emplace_back(workspace_bytes);
        }
    }

    MatmulPlanCache::~MatmulPlanCache() {
        for (auto& [key, choice] : choices_) {
            if (choice.layout_a != nullptr) {
                (void)cublasLtMatrixLayoutDestroy(choice.layout_a);
            }
            if (choice.layout_b != nullptr) {
                (void)cublasLtMatrixLayoutDestroy(choice.layout_b);
            }
            if (choice.layout_c != nullptr) {
                (void)cublasLtMatrixLayoutDestroy(choice.layout_c);
            }
            if (choice.operation != nullptr) {
                (void)cublasLtMatmulDescDestroy(choice.operation);
            }
        }
    }

    void MatmulPlanCache::run_lt(CublasHandles& handles, const Choice& choice, f64 alpha,
                                 const f64* a, const f64* b, f64 beta, f64* c,
                                 cudaStream_t stream, usize slot) {
        cudax::DeviceBuf<u8>& workspace = workspaces_.at(slot);
        ERI_CUBLAS_CHECK(cublasLtMatmul(handles.lt(), choice.operation, &alpha, a,
                                        choice.layout_a, b, choice.layout_b, &beta, c,
                                        choice.layout_c, c, choice.layout_c, &choice.algo,
                                        workspace.data(), workspace.size_bytes(), stream));
    }

    void MatmulPlanCache::prepare(CublasHandles& handles, const MatmulKey& key, const f64* a,
                                  const f64* b, f64* c_scratch, cudaStream_t stream, bool search) {
        if (choices_.contains(key)) {
            return;
        }
        Choice choice;
        if (!search) {
            choice.use_lt = false; // plain cublasDgemm, nothing benchmarked
            choices_.emplace(key, choice);
            return;
        }

        // Descriptors live as long as the cache entry.
        ERI_CUBLAS_CHECK(cublasLtMatmulDescCreate(&choice.operation, CUBLAS_COMPUTE_64F,
                                                  CUDA_R_64F));
        const cublasOperation_t trans_a = CUBLAS_OP_T;
        const cublasOperation_t trans_b = CUBLAS_OP_N;
        ERI_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            choice.operation, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)));
        ERI_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            choice.operation, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)));
        ERI_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&choice.layout_a, CUDA_R_64F, key.k, key.m,
                                                    checked_int(key.lda, "lda")));
        ERI_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&choice.layout_b, CUDA_R_64F, key.k, key.n,
                                                    checked_int(key.ldb, "ldb")));
        ERI_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&choice.layout_c, CUDA_R_64F, key.m, key.n,
                                                    checked_int(key.ldc, "ldc")));

        cublasLtMatmulPreference_t preference = nullptr;
        ERI_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&preference));
        const usize workspace_limit = workspaces_.front().size_bytes();
        ERI_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_limit,
            sizeof(workspace_limit)));

        cublasLtMatmulHeuristicResult_t results[16];
        int                             found  = 0;
        const cublasStatus_t            status = cublasLtMatmulAlgoGetHeuristic(
            handles.lt(), choice.operation, choice.layout_a, choice.layout_b, choice.layout_c,
            choice.layout_c, preference, 16, results, &found);
        (void)cublasLtMatmulPreferenceDestroy(preference);

        // Benchmark every viable Lt algorithm on the real operands (beta = 0
        // into the scratch output, so nothing is corrupted)…
        f64 best_ms = std::numeric_limits<f64>::infinity();
        if (status == CUBLAS_STATUS_SUCCESS) {
            for (int index = 0; index < found; ++index) {
                const auto& algo = results[index].algo;
                bool        ok   = true;
                const f64   ms   = time_ms(
                    [&] {
                        const f64            alpha  = 1.0;
                        const f64            beta   = 0.0;
                        const cublasStatus_t result = cublasLtMatmul(
                            handles.lt(), choice.operation, &alpha, a, choice.layout_a, b,
                            choice.layout_b, &beta, c_scratch, choice.layout_c, c_scratch,
                            choice.layout_c, &algo, workspaces_.front().data(),
                            workspaces_.front().size_bytes(), stream);
                        if (result != CUBLAS_STATUS_SUCCESS) {
                            ok = false;
                        }
                    },
                    stream);
                if (ok && ms < best_ms) {
                    best_ms                = ms;
                    choice.algo            = algo;
                    choice.heuristic_index = index;
                    choice.use_lt          = true;
                }
            }
        }
        choice.lt_ms = best_ms;

        // …then plain Dgemm, which both competes and serves as the fallback.
        ERI_CUBLAS_CHECK(cublasSetStream(handles.blas(), stream));
        choice.dgemm_ms = time_ms(
            [&] {
                const f64 alpha = 1.0;
                const f64 beta  = 0.0;
                ERI_CUBLAS_CHECK(cublasDgemm(
                    handles.blas(), CUBLAS_OP_T, CUBLAS_OP_N, checked_int(key.m, "m"),
                    checked_int(key.n, "n"), checked_int(key.k, "k"), &alpha, a,
                    checked_int(key.lda, "lda"), b, checked_int(key.ldb, "ldb"), &beta,
                    c_scratch, checked_int(key.ldc, "ldc")));
            },
            stream);
        if (choice.dgemm_ms < choice.lt_ms) {
            choice.use_lt = false;
        }

        choices_.emplace(key, choice);
    }

    void MatmulPlanCache::execute(CublasHandles& handles, const MatmulKey& key, f64 alpha,
                                  const f64* a, const f64* b, f64 beta, f64* c,
                                  cudaStream_t stream, usize slot) {
        const auto found = choices_.find(key);
        if (found == choices_.end()) {
            throw std::logic_error("matmul shape was not prepared");
        }
        const Choice& choice = found->second;
        if (choice.use_lt) {
            run_lt(handles, choice, alpha, a, b, beta, c, stream, slot);
        } else {
            ERI_CUBLAS_CHECK(cublasSetStream(handles.blas(), stream));
            ERI_CUBLAS_CHECK(cublasDgemm(
                handles.blas(), CUBLAS_OP_T, CUBLAS_OP_N, checked_int(key.m, "m"),
                checked_int(key.n, "n"), checked_int(key.k, "k"), &alpha, a,
                checked_int(key.lda, "lda"), b, checked_int(key.ldb, "ldb"), &beta, c,
                checked_int(key.ldc, "ldc")));
        }
    }

    std::vector<std::string> MatmulPlanCache::descriptions() const {
        std::vector<std::string> lines;
        lines.reserve(choices_.size());
        for (const auto& [key, choice] : choices_) {
            std::string line = std::to_string(key.m) + "x" + std::to_string(key.n) + " k="
                               + std::to_string(key.k) + ": ";
            if (choice.use_lt) {
                line += "cublasLt algo #" + std::to_string(choice.heuristic_index) + " ("
                        + std::to_string(choice.lt_ms) + " ms; Dgemm "
                        + std::to_string(choice.dgemm_ms) + " ms)";
            } else if (choice.dgemm_ms == 0.0 && choice.heuristic_index < 0) {
                line += "cublasDgemm (algorithm search off)";
            } else {
                line += "cublasDgemm (" + std::to_string(choice.dgemm_ms) + " ms";
                if (choice.heuristic_index >= 0) {
                    line += "; best Lt " + std::to_string(choice.lt_ms) + " ms";
                }
                line += ")";
            }
            lines.push_back(std::move(line));
        }
        return lines;
    }

} // namespace fourier_sto::cuda

#pragma once

/*
 * gto-eri on the GPU: a converged Gaussian expansion of STO ERIs (gto_expansion.hpp), a whole shell
 * quartet at once.
 *
 * A shell is one (centre, n, l, zeta); its 2l+1 real harmonics share the radial Gaussian
 * expansion, so a shell quartet's (2la+1)(2lb+1)(2lc+1)(2ld+1) integrals share every primitive
 * quantity -- pair exponents and centres, Boys values, the Hermite R table. Per primitive
 * quartet the device does
 *
 *     W_i[c][a] += sum_b  C^ket_k[c][b] (-1)^|b|  R_ik[a + b]          (Hermite a on the bra)
 *
 * and per bra primitive pair, after all kets, I[b][c] += sum_a C^bra_i[b][a] W_i[c][a], where b
 * and c run over the spherical component pairs (ma, mb) and (mc, md). Everything else -- the
 * trapezoid expansion of r^k e^(-zeta r), the McMurchie-Davidson E and R recursions, Schwarz
 * screening of primitive quartets against sorted kets, the refinement ladder kSteps and its
 * stopping rule -- is the original CPU implementation's. Two differences: the Schwarz factor of a primitive pair
 * is the maximum over its components (a superset of per-component quartets, so never
 * less accurate), and the Boys function below T = 35 is a Taylor table (8 terms, step 0.05)
 * instead of a series, the same to ~1e-16 relative.
 *
 * Long-range operator (Options::omega > 0): over Gaussians, erf(omega r)/r is 1/r with the
 * reduced exponent alpha = p q / (p + q) replaced by alpha w^2 / (alpha + w^2) and the prefactor
 * scaled by sqrt(w^2 / (alpha + w^2)). The 1/r Schwarz screen stays: it bounds these integrals too.
 *
 * Sums run in a fixed order, so a result does not depend on the launch configuration or on
 * which stream computed it.
 */

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace gto_eri_gpu {

    // Per shell. The contraction kernel's shared-memory index tables are sized for l <= 3.
    inline constexpr int kMaxL = 3;

    struct Shell {
        int                   n    = 1;
        int                   l    = 0;
        double                zeta = 1.0;
        std::array<double, 3> center{0.0, 0.0, 0.0};
    };

    // Throws std::invalid_argument.
    void validate(const Shell& shell);

    struct Options {
        double rel_tol     = 1e-12; // stop when every component has |I_k - I_(k-1)| <= max(abs_tol, rel_tol |I_k|) ...
        double abs_tol     = 1e-13;
        int    confirm     = 2;     // ... for this many consecutive levels (gto_eri::Options::confirm)
        double omega       = 0.0;   // 0: 1/r; > 0: the long-range operator erf(omega r)/r
        double screen_tol  = 1e-21; // skip primitive quartets whose Schwarz bound is below this
        int    start_level = 0;     // first level of gto_eri::kSteps to compute
        int    max_level   = -1;    // last level (-1: all)
        int    r_bytes     = 32768; // shared memory for R tables per block (tuning)
    };

    struct LevelStats {
        double             h = 0.0;
        std::array<int, 4> gaussians{};
        std::int64_t       quartets = 0; // primitive quartets evaluated
        double             seconds  = 0.0;
    };

    struct ShellQuartetResult {
        std::array<int, 4>      l{};
        std::vector<double>     value;           // [ma][mb][mc][md], index m + l
        std::vector<double>     estimated_error; // |I_k - I_(k-1)| per component
        int                     level     = -1;  // the kSteps level the values come from
        bool                    converged = false;
        std::vector<LevelStats> levels;
    };

    // One CUDA stream and its buffers. Not thread-safe: use one Engine per host thread.
    class Engine {
    public:
        explicit Engine(int device = 0);
        ~Engine();
        Engine(const Engine&)            = delete;
        Engine& operator=(const Engine&) = delete;

        [[nodiscard]] ShellQuartetResult compute(const std::array<Shell, 4>& shells, const Options& options);

        // One refinement level (trapezoid step h): the shell quartet's values, [ma][mb][mc][md].
        [[nodiscard]] std::vector<double> level_values(const std::array<Shell, 4>& shells, double h, const Options& options,
                                                       LevelStats* stats = nullptr);

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

} // namespace gto_eri_gpu

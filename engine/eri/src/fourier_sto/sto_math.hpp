#pragma once

/*
 * Small STO helpers shared by the exact two- and three-centre ERI passes (internal header):
 * normalisations, Condon-Shortley-free associated Legendre functions, the closed-form radial
 * potential of a one-centre density, and a row-major A B^T GEMM.
 */

#include "types.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

#ifdef ERI_HAVE_BLAS
extern "C" void dgemm_(const char* transa, const char* transb, const int* m, const int* n, const int* k,
                       const double* alpha, const double* a, const int* lda, const double* b, const int* ldb,
                       const double* beta, double* c, const int* ldc);
#endif

namespace fourier_sto::sto_math {

    inline constexpr f64 kPi = std::numbers::pi;

    /** C (m x n, row-major) = alpha A B^T + beta C; A is m x k, B is n x k, both row-major. */
    inline void gemm_abt(usize m, usize n, usize k, f64 alpha, const f64* a, const f64* b, f64 beta, f64* c) {
        if (m == 0 || n == 0) {
            return;
        }
#ifdef ERI_HAVE_BLAS
        const int  mi = static_cast<int>(m), ni = static_cast<int>(n), ki = static_cast<int>(k);
        const char t = 'T', nn = 'N';
        dgemm_(&t, &nn, &ni, &mi, &ki, &alpha, b, &ki, a, &ki, &beta, c, &ni);
#else
        for (usize i = 0; i < m; ++i) {
            for (usize j = 0; j < n; ++j) {
                f64 s = 0.0;
                for (usize p = 0; p < k; ++p) {
                    s += a[i * k + p] * b[j * k + p];
                }
                c[i * n + j] = alpha * s + beta * c[i * n + j];
            }
        }
#endif
    }

    inline f64 log_factorial(int n) { return std::lgamma(static_cast<f64>(n) + 1.0); }

    /** Radial normalisation (2 zeta)^(n+1/2) / sqrt((2n)!). */
    inline f64 sto_norm(int n, f64 zeta) {
        return std::exp((n + 0.5) * std::log(2.0 * zeta) - 0.5 * log_factorial(2 * n));
    }

    /** sqrt((2l+1)/(4 pi) (l-m)!/(l+m)!), m >= 0. */
    inline f64 ylm_norm(int l, int am) {
        return std::sqrt((2.0 * l + 1.0) / (4.0 * kPi) * std::exp(log_factorial(l - am) - log_factorial(l + am)));
    }

    /** Condon-Shortley-free P_l^m(cos) from (cos, sin >= 0), m >= 0. */
    inline f64 assoc_legendre(int l, int am, f64 c, f64 s) {
        f64 pmm = 1.0;
        for (int i = 1; i <= am; ++i) {
            pmm *= (2.0 * i - 1.0) * s;
        }
        if (l == am) {
            return pmm;
        }
        f64 p1 = c * (2.0 * am + 1.0) * pmm;
        for (int k = am + 2; k <= l; ++k) {
            const f64 p2 = ((2.0 * k - 1.0) * c * p1 - (k + am - 1.0) * pmm) / (k - am);
            pmm          = p1;
            p1           = p2;
        }
        return p1;
    }

    /** x^k for a small non-negative integer k. */
    inline f64 ipow(f64 x, int k) {
        f64 r = 1.0;
        for (; k > 0; --k) {
            r *= x;
        }
        return r;
    }

    /**
     * Radial part of the potential of r^Np e^(-alpha r) Y_LM:
     *   v_L(r) = r^-(L+1) int_0^r s^(Np+2+L) e^-(alpha s) ds + r^L int_r^inf s^(Np+1-L) e^-(alpha s) ds.
     * The r-independent constants are formed once per (Np, alpha, L).
     */
    class PotentialRadial {
      public:
        PotentialRadial(int big_l, int np, f64 alpha)
            : big_l_(big_l), k1_(np + 2 + big_l), k2_(np + 1 - big_l), alpha_(alpha) { // k2 >= 1: L <= Np
            a1_    = std::exp(log_factorial(k1_) - (k1_ + 1) * std::log(alpha));
            a2_    = std::exp(log_factorial(k2_) - (k2_ + 1) * std::log(alpha));
            lf1_   = log_factorial(k1_);
            lf1p_  = log_factorial(k1_ + 1);
            lf2_   = log_factorial(k2_);
            lf2p_  = log_factorial(k2_ + 1);
            // Beyond far_ the density has no charge left that matters: both incomplete-gamma remainders, the second
            // one relative to the first term, are below 1e-20 (each is at most k + 1 times its largest term).
            far_ = std::max(k1_, k2_) + 1.0;
            const auto remainder = [&](f64 x) {
                const f64 q1 = std::log(k1_ + 1.0) - x + k1_ * std::log(x) - lf1_;
                const f64 q2 = std::log(k2_ + 1.0) - x + k2_ * std::log(x) - lf2_;
                return std::max(q1, q2 + (2 * big_l_ + 1) * std::log(x) + lf2_ - lf1_);
            };
            while (remainder(far_) > -46.1) {
                far_ += 1.0;
            }
        }

        [[nodiscard]] f64 operator()(f64 r) const {
            const f64 x = alpha_ * r;
            if (x >= far_) {
                return a1_ / ipow(r, big_l_ + 1);
            }
            return a1_ * lower(k1_, x, lf1_, lf1p_) / ipow(r, big_l_ + 1) + a2_ * upper(k2_, x, lf2_, lf2p_) * ipow(r, big_l_);
        }

      private:
        int big_l_, k1_, k2_;
        f64 alpha_, a1_, a2_, lf1_, lf1p_, lf2_, lf2p_, far_;

        // P(k+1, x) and Q(k+1, x), regularized incomplete gamma of integer order, each from its
        // cancellation-free side (lf = ln k!, lfp = ln (k+1)!).
        static f64 series_p(int k, f64 x, f64 lfp) {
            f64 t = std::exp(-x + (k + 1) * std::log(x) - lfp);
            f64 p = 0.0;
            for (int j = k + 1; j < k + 1000; ++j) {
                p += t;
                t *= x / (j + 1.0);
                if (t < 1e-18 * p) {
                    break;
                }
            }
            return p;
        }
        static f64 series_q(int k, f64 x, f64 lf) {
            f64 t = std::exp(-x + k * std::log(x) - lf);
            f64 q = 0.0;
            for (int j = k; j >= 0; --j) {
                q += t;
                t *= j / x;
            }
            return q;
        }
        static f64 lower(int k, f64 x, f64 lf, f64 lfp) {
            if (x <= 0.0) {
                return 0.0;
            }
            return x >= k + 1.0 ? 1.0 - series_q(k, x, lf) : series_p(k, x, lfp);
        }
        static f64 upper(int k, f64 x, f64 lf, f64 lfp) {
            if (x <= 0.0) {
                return 1.0;
            }
            return x >= k + 1.0 ? series_q(k, x, lf) : 1.0 - series_p(k, x, lfp);
        }
    };

} // namespace fourier_sto::sto_math

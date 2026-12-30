#pragma once

/*
 * VV10 nonlocal correlation (Vydrov and Van Voorhis, J. Chem. Phys. 133, 244103 (2010)), host and device.
 *
 *   E = int rho(r) [beta + 1/2 int rho(r') Phi(r, r') dr'] dr,   Phi = -3 / (2 g g' (g + g')),
 *   g = w0(r) R^2 + k(r),  g' = w0(r') R^2 + k(r'),  R = |r - r'|,
 *   w0 = sqrt(C |grad rho / rho|^4 + 4 pi rho / 3),  k = b 1.5 pi (rho / 9 pi)^(1/6).
 */

#include "sto_dft/hd.hpp"
#include "types.hpp"

#include <cmath>

namespace sto_dft {

    /** Points with less density than this neither feel nor source the nonlocal energy. */
    inline constexpr f64 kVv10DensityFloor = 1e-8;

    inline constexpr f64 kPi = 3.14159265358979323846;

    struct Vv10Point {
        f64 w0, k;
        f64 rho_dw0_drho; // rho x dw0/drho
        f64 rho_dw0_dsigma;
        f64 rho_dk_drho;
    };

    STO_DFT_HD f64 vv10_beta(f64 b) { return pow(3.0 / (b * b), 0.75) / 32.0; }

    STO_DFT_HD Vv10Point vv10_point(f64 rho, f64 sigma, f64 b, f64 c) {
        const f64 s        = sigma / (rho * rho);
        const f64 gradient = c * s * s; // C |grad rho|^4 / rho^4
        const f64 plasma   = 4.0 * kPi / 3.0 * rho;
        const f64 w0       = sqrt(gradient + plasma);
        const f64 k        = b * 1.5 * kPi * pow(rho / (9.0 * kPi), 1.0 / 6.0);
        // d(w0^2)/drho = -4 gradient/rho + plasma/rho; d(w0^2)/dsigma = 2 C sigma / rho^4
        return {w0, k, (0.5 * plasma - 2.0 * gradient) / w0, c * s / (rho * w0), k / 6.0};
    }

    /** Running sums over the source points r'. */
    template<typename T>
    struct Vv10Sums {
        T f = 0, u = 0, w = 0;
    };
    using Vv10Sum = Vv10Sums<f64>;

    /** 1/x to within two units in the last place. A double-precision division costs the GPU as much as
     *  the rest of vv10_add; x is always well inside the range of single precision there. */
    STO_DFT_HD f64 reciprocal(f64 x) {
#ifdef __CUDA_ARCH__
        const f64 guess = 1.0F / static_cast<f32>(x);
        const f64 error = fma(-x, guess, 1.0);
        return fma(guess, fma(error, error, error), guess);
#else
        return 1.0 / x;
#endif
    }
    STO_DFT_HD f32 reciprocal(f32 x) { return 1.0F / x; }

    template<typename T>
    STO_DFT_HD void vv10_add(Vv10Sums<T>& sum, T r2, T w0, T k, T w0_source, T k_source, T weight_rho) {
        const T g   = r2 * w0 + k;
        const T gp  = r2 * w0_source + k_source;
        const T gt  = g + gp;
        const T inv = reciprocal(g * gp * gt);
        const T t   = weight_rho * inv;
        const T v   = t * (gt + g) * gp * inv; // t (1/g + 1/gt)
        sum.f += t;
        sum.u += v;
        sum.w += v * r2;
    }

    /**
     * What multiplies r - r' in the gradient of weight_rho x Phi(r, r') with respect to r, the densities of
     * both points held fixed: 2 weight_rho dPhi/d(R^2).
     */
    template<typename T>
    STO_DFT_HD T vv10_pair_slope(T r2, T w0, T k, T w0_source, T k_source, T weight_rho) {
        const T g = r2 * w0 + k, gp = r2 * w0_source + k_source, gt = g + gp;
        const T inv = reciprocal(g * gp * gt);
        return static_cast<T>(3) * weight_rho * inv * ((w0 * gp * gt + w0_source * g * gt + (w0 + w0_source) * g * gp) * inv);
    }

    struct Vv10Value {
        f64 exc, vrho, vsigma;
    };

    STO_DFT_HD Vv10Value vv10_finish(const Vv10Sum& sum, const Vv10Point& p, f64 beta) {
        const f64 f = -1.5 * sum.f;
        return {beta + 0.5 * f, beta + f + 1.5 * (sum.u * p.rho_dk_drho + sum.w * p.rho_dw0_drho),
                1.5 * sum.w * p.rho_dw0_dsigma};
    }

} // namespace sto_dft

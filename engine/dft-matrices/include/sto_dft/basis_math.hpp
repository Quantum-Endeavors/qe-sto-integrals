#pragma once

/*
 * One basis function at one point: value, Cartesian gradient and second derivatives, host and device.
 *
 * Slater functions follow docs/conventions.md: phi = N r^(n-1) e^(-zeta r) S_lm with orthonormal real
 * harmonics and no Condon-Shortley phase. They are evaluated as f(r) x (solid harmonic), f(r) =
 * N r^(n-1-l) e^(-zeta r), so nothing is singular on the nucleus.
 *
 * Contracted Cartesian Gaussians exist for one purpose: comparing every matrix with an independent
 * Gaussian program (tests/). They are not a product input.
 */

#include "sto_dft/hd.hpp"
#include "types.hpp"

#include <cmath>

namespace sto_dft {

    /** Highest shell the grid evaluation handles; the one place that sets it. */
    inline constexpr int kMaxL = 4;

    /** Coefficients of Pi_l^m(z, s) = sum_k a_k s^k z^(l-m-2k), s = r^2: a[l][|m|][k]. */
    struct SolidHarmonicTable {
        f64 a[kMaxL + 1][kMaxL + 1][kMaxL / 2 + 1];
    };

    /** Non-owning view of a basis, passed to kernels by value. */
    struct BasisView {
        int                n         = 0; // functions
        bool               slater    = true;
        const f64*         centers   = nullptr; // atoms x 3
        const i32*         atom      = nullptr; // n
        const i32*         quantum   = nullptr; // Slater: n x 3 (n, l, m); Gaussian: n x 3 powers
        const f64*         zeta      = nullptr; // Slater
        const f64*         norm      = nullptr; // Slater, radial x angular
        const i32*         primitive = nullptr; // Gaussian: n + 1 offsets
        const f64*         exponent  = nullptr; // Gaussian primitives
        const f64*         weight    = nullptr;
        SolidHarmonicTable harmonics{};
    };

    template<typename T>
    struct ValueGradientOf {
        T v, x, y, z;
    };
    using ValueGradient = ValueGradientOf<f64>;

    /**
     * A number and its derivative along one direction. Evaluating the gradient of a function with it gives
     * the Hessian times that direction, which is all the forces need of the second derivatives.
     */
    struct Dual {
        f64 v, d;

        STO_DFT_HD Dual(f64 value = 0.0, f64 derivative = 0.0) : v(value), d(derivative) { }
        STO_DFT_HD Dual& operator+=(const Dual& o) {
            v += o.v;
            d += o.d;
            return *this;
        }
        STO_DFT_HD Dual& operator-=(const Dual& o) {
            v -= o.v;
            d -= o.d;
            return *this;
        }
        STO_DFT_HD Dual& operator*=(const Dual& o) { return *this = Dual{v * o.v, v * o.d + d * o.v}; }
    };
    STO_DFT_HD Dual operator+(Dual a, const Dual& b) { return a += b; }
    STO_DFT_HD Dual operator-(Dual a, const Dual& b) { return a -= b; }
    STO_DFT_HD Dual operator-(const Dual& a) { return {-a.v, -a.d}; }
    STO_DFT_HD Dual operator*(Dual a, const Dual& b) { return a *= b; }
    STO_DFT_HD Dual operator/(const Dual& a, const Dual& b) {
        const f64 q = a.v / b.v;
        return {q, (a.d - q * b.d) / b.v};
    }
    STO_DFT_HD Dual exponential(const Dual& a) {
        const f64 e = exp(a.v);
        return {e, e * a.d};
    }
    STO_DFT_HD Dual square_root(const Dual& a) {
        const f64 r = sqrt(a.v);
        return {r, r > 0.0 ? 0.5 * a.d / r : 0.0};
    }
    STO_DFT_HD f64 exponential(f64 a) { return exp(a); }
    STO_DFT_HD f64 square_root(f64 a) { return sqrt(a); }
    STO_DFT_HD f64 value_of(f64 a) { return a; }
    STO_DFT_HD f64 value_of(const Dual& a) { return a.v; }

    template<typename T>
    STO_DFT_HD T int_power(T x, int e) {
        T r = 1.0;
        for (int i = 0; i < e; ++i) r *= x;
        return r;
    }

    /** The solid harmonic r^l S_lm without its normalization, and its gradient. */
    template<typename T>
    STO_DFT_HD ValueGradientOf<T> solid_harmonic(const SolidHarmonicTable& table, int l, int m, T x, T y, T z) {
        const int am = m < 0 ? -m : m;
        const T   s  = x * x + y * y + z * z;
        // A + iB = (x + iy)^am, and the power below it
        T a = 1.0, b = 0.0, a1 = 0.0, b1 = 0.0;
        for (int j = 0; j < am; ++j) {
            a1 = a;
            b1 = b;
            a  = x * a1 - y * b1;
            b  = x * b1 + y * a1;
        }
        T pi = 0.0, pi_z = 0.0, pi_s = 0.0;
        for (int k = 0; 2 * k <= l - am; ++k) {
            const int pz = l - am - 2 * k;
            const f64 c  = table.a[l][am][k];
            const T   sk = int_power(s, k), zp = int_power(z, pz);
            pi += c * sk * zp;
            if (pz > 0) pi_z += c * pz * sk * int_power(z, pz - 1);
            if (k > 0) pi_s += c * k * int_power(s, k - 1) * zp;
        }
        const T   ang   = m >= 0 ? a : b;
        const T   ang_x = static_cast<f64>(am) * (m >= 0 ? a1 : b1);
        const T   ang_y = static_cast<f64>(am) * (m >= 0 ? -b1 : a1);
        return {pi * ang, 2.0 * x * pi_s * ang + pi * ang_x, 2.0 * y * pi_s * ang + pi * ang_y,
                (pi_z + 2.0 * z * pi_s) * ang};
    }

    /** Function `i` at (px, py, pz). */
    template<typename T>
    STO_DFT_HD ValueGradientOf<T> evaluate(const BasisView& basis, int i, T px, T py, T pz) {
        const f64* c = basis.centers + 3 * basis.atom[i];
        const T    x = px - c[0], y = py - c[1], z = pz - c[2];
        const i32* q = basis.quantum + 3 * i;
        if (basis.slater) {
            const int l = q[1], power = q[0] - 1 - l;
            const f64 zeta = basis.zeta[i];
            const T   r    = square_root(x * x + y * y + z * z);
            const T   e    = basis.norm[i] * exponential(-zeta * r);
            const T   f    = e * int_power(r, power);
            // f'(r)/r = N e^(-zeta r) r^(power-2) (power - zeta r); x/r stays bounded at the nucleus,
            // where the gradient of an s function has no direction and is taken as zero
            T fr = 0.0;
            if (value_of(r) > 0.0) {
                const T inv = 1.0 / r;
                fr            = power == 0 ? -zeta * e * inv : f * (static_cast<f64>(power) - zeta * r) * inv * inv;
            }
            const ValueGradientOf<T> h = solid_harmonic(basis.harmonics, l, q[2], x, y, z);
            return {f * h.v, fr * x * h.v + f * h.x, fr * y * h.v + f * h.y, fr * z * h.v + f * h.z};
        }
        const T r2 = x * x + y * y + z * z;
        T radial = 0.0, slope = 0.0;
        for (int k = basis.primitive[i]; k < basis.primitive[i + 1]; ++k) {
            const T t = basis.weight[k] * exponential(-basis.exponent[k] * r2);
            radial += t;
            slope -= 2.0 * basis.exponent[k] * t;
        }
        const T xa = int_power(x, q[0]), yb = int_power(y, q[1]), zc = int_power(z, q[2]);
        const T poly = xa * yb * zc;
        const T dx   = q[0] > 0 ? static_cast<f64>(q[0]) * int_power(x, q[0] - 1) * yb * zc : T{0.0};
        const T dy   = q[1] > 0 ? static_cast<f64>(q[1]) * int_power(y, q[1] - 1) * xa * zc : T{0.0};
        const T dz   = q[2] > 0 ? static_cast<f64>(q[2]) * int_power(z, q[2] - 1) * xa * yb : T{0.0};
        return {poly * radial, dx * radial + poly * slope * x, dy * radial + poly * slope * y,
                dz * radial + poly * slope * z};
    }

    /** The Hessian of function `i` at (px, py, pz) times the vector (vx, vy, vz), in x, y, z of the result. */
    STO_DFT_HD ValueGradient hessian_times(const BasisView& basis, int i, f64 px, f64 py, f64 pz, f64 vx, f64 vy, f64 vz) {
        const ValueGradientOf<Dual> h = evaluate(basis, i, Dual{px, vx}, Dual{py, vy}, Dual{pz, vz});
        return {h.v.d, h.x.d, h.y.d, h.z.d};
    }

} // namespace sto_dft

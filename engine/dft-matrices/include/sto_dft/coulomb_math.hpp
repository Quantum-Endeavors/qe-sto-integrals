#pragma once

/*
 * The potential of a density that is given as spherical harmonics around every atom, at any point, host
 * and device: V(p) = sum_A sum_lm U^A_lm(|p - A|) Y_lm(direction of p - A). U is known at the radii of the
 * grid's shells and interpolated in between.
 */

#include "sto_dft/hd.hpp"
#include "types.hpp"

#include <cmath>

namespace sto_dft {

    /** Shells an interpolation uses. */
    inline constexpr int kStencil = 8;

    /**
     * From this distance on (bohr) r^(l+1) U_l is interpolated instead of U_l: it is constant where the
     * atom's density has ended, so that the far field is exact although the shells are far apart there.
     */
    inline constexpr f64 kFarField = 6.0;

    /** Recurrence of the normalized Legendre functions, (degree + 1)^2 each. */
    struct HarmonicView {
        int        degree = 0;
        const f64* a      = nullptr; // P_lm = a_lm (z P_(l-1)m - b_lm P_(l-2)m)
        const f64* b      = nullptr;
    };

    /**
     * Calls visit(l, m, Y_lm) for every l <= degree, with orthonormal real harmonics of the unit vector
     * (x, y, z); m by m, l ascending within each. visit may skip a pair but not stop.
     */
    template<typename Visit>
    STO_DFT_HD void for_each_harmonic(const HarmonicView& table, int degree, f64 x, f64 y, f64 z, Visit&& visit) {
        constexpr f64 kSqrt2 = 1.41421356237309504880;
        f64           c = 1.0, s = 0.0, diagonal = 0.28209479177387814347; // sqrt(1 / 4 pi)
        const int     stride = table.degree + 1;
        for (int m = 0; m <= degree; ++m) {
            if (m > 0) {
                const f64 c1 = c;
                c            = c1 * x - s * y;
                s            = c1 * y + s * x;
                diagonal *= table.a[m * stride + m];
            }
            const f64 norm = m > 0 ? kSqrt2 : 1.0;
            f64       p0 = 0.0, p1 = diagonal;
            for (int l = m;; ++l) {
                visit(l, m, norm * p1 * c);
                if (m > 0) visit(l, -m, norm * p1 * s);
                if (l == degree) break;
                const f64 next = table.a[(l + 1) * stride + m] * (z * p1 - table.b[(l + 1) * stride + m] * p0);
                p0             = p1;
                p1             = next;
            }
        }
    }

    /** The radii at which U is known: r = -scale ln(1 - t^3), t = sin^2(angle / 2), angles nearly equidistant. */
    struct RadialView {
        int        count  = 0;
        f64        scale  = 0.0;
        const f64* angle  = nullptr;
        const f64* radius = nullptr;
    };

    struct RadialStencil {
        int first;            // the first of the kStencil shells
        f64 weight[kStencil]; // Lagrange's
        f64 ratio[kStencil];  // the shell's radius over r in the far field, else 1
    };

    STO_DFT_HD f64 radial_angle(f64 scale, f64 r) {
        // both t and 1 - t without cancellation
        const f64 cube = -expm1(-r / scale), t = cbrt(cube);
        const f64 rest = exp(-r / scale) / (1.0 + t + t * t);
        return 2.0 * atan2(sqrt(t), sqrt(rest));
    }

    /** The angle of the distance r, no further out than the last shell: beyond it, r^(l+1) U_l has its value there. */
    STO_DFT_HD f64 bounded_angle(const RadialView& radial, f64 r) {
        return r < radial.radius[radial.count - 1] ? radial_angle(radial.scale, r) : radial.angle[radial.count - 1];
    }

    /** The first of the shells between which the angle lies in the middle. */
    STO_DFT_HD int stencil_start(const RadialView& radial, f64 angle) {
        // Gauss-Legendre nodes are at pi (k + 3/4) / (n + 1/2) to a fraction of their spacing
        const int near = static_cast<int>(floor(angle * (radial.count + 0.5) / 3.14159265358979323846 - 0.75));
        int       first = near - kStencil / 2 + 1;
        if (first > radial.count - kStencil) first = radial.count - kStencil;
        return first < 0 ? 0 : first;
    }

    /** How to interpolate for the distance r between the shells from `first` on. */
    STO_DFT_HD RadialStencil radial_stencil(const RadialView& radial, f64 r, f64 angle, int first) {
        RadialStencil out;
        out.first      = first;
        const bool far = r >= kFarField;
        for (int i = 0; i < kStencil; ++i) {
            f64 w = 1.0;
            for (int j = 0; j < kStencil; ++j)
                if (j != i)
                    w *= (angle - radial.angle[first + j]) / (radial.angle[first + i] - radial.angle[first + j]);
            out.weight[i] = w;
            out.ratio[i]  = far ? radial.radius[first + i] / r : 1.0;
        }
        return out;
    }

    STO_DFT_HD RadialStencil radial_stencil(const RadialView& radial, f64 r) {
        const f64 angle = bounded_angle(radial, r);
        return radial_stencil(radial, r, angle, stencil_start(radial, angle));
    }

    /** One atom's part of V at (x, y, z) from the atom. `u`: (degree + 1)^2 x shells, U_lm at l^2 + l + m. */
    STO_DFT_HD f64 atom_potential(const HarmonicView& table, const RadialView& radial, const f64* u, const i32* degrees,
                                  f64 x, f64 y, f64 z) {
        const f64           r  = sqrt(x * x + y * y + z * z);
        const RadialStencil at = radial_stencil(radial, r);
        int                 degree = 0; // the highest any of the shells needs
        for (int i = 0; i < kStencil; ++i)
            if (degrees[at.first + i] > degree) degree = degrees[at.first + i];
        const f64  inv   = r > 0.0 ? 1.0 / r : 0.0;
        f64        start[kStencil], factor[kStencil]; // weight x ratio^(l + 1), at l = m and running
        for (int i = 0; i < kStencil; ++i) start[i] = factor[i] = at.weight[i] * at.ratio[i];
        f64 sum = 0.0;
        for_each_harmonic(table, degree, x * inv, y * inv, r > 0.0 ? z * inv : 1.0, [&](int l, int m, f64 value) {
            if (m >= 0) { // a new l; -m follows with the same factors
                if (l == m) {
                    for (int i = 0; i < kStencil; ++i) {
                        if (m > 0) start[i] *= at.ratio[i];
                        factor[i] = start[i];
                    }
                } else {
                    for (int i = 0; i < kStencil; ++i) factor[i] *= at.ratio[i];
                }
            }
            const f64* values = u + (l * l + l + m) * radial.count + at.first;
            f64        radial_part = 0.0;
            for (int i = 0; i < kStencil; ++i) radial_part += factor[i] * values[i];
            sum += radial_part * value;
        });
        return sum;
    }

} // namespace sto_dft

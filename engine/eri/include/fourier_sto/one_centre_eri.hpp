#pragma once

/*
 * Exact one-centre ERIs over Slater functions (doc/one-centre-closed-form.md).
 *
 * When all four STOs of (ab|cd) sit on one atom the integral has a closed form: a finite sum
 * over multipoles L of 4 pi / (2L+1) x (sum over M of two real Gaunt coefficients) x a radial
 * term R^L made of two finite, all-positive series U. It is exact to ~1e-15 relative and
 * costs ~35-100 ns per integral, where the momentum-space contraction truncates at K (its
 * worst error, up to several Eh for tight s cores, is exactly on these integrals).
 *
 * The packed ERI writer (eri_output.hpp) uses build_one_centre_patch() to overwrite every
 * one-centre entry of the tensor with this value as it streams the tensor to disk.
 *
 * Conventions are the pipeline's: normalized STOs N r^(n-1) e^(-zeta r) Y_lm with
 * N = (2 zeta)^(n+1/2) / sqrt((2n)!) and real, orthonormal, Condon-Shortley-free harmonics
 * (m > 0 cos, m < 0 sin). The Gaunt coefficients and factorials are precomputed constants
 * (src/fourier_sto/one_centre_tables.inc, from tools/generate_one_centre_tables.py); l <= 4.
 */

#include "types.hpp"

#include <span>

namespace fourier_sto {

    /** Highest orbital angular momentum the precomputed Gaunt table covers. */
    inline constexpr int kOneCentreLmax = 4;

    struct Sto {
        int n    = 1;
        int l    = 0;
        int m    = 0;
        f64 zeta = 1.0;
    };

    /** (ab|cd), chemists' notation, all four functions on one centre. Throws on l > 4. */
    [[nodiscard]] f64 one_centre_eri(const Sto& a, const Sto& b, const Sto& c, const Sto& d);

    /**
     * Real Gaunt coefficient integral of Y_l1m1 Y_l2m2 Y_LM over the sphere, from the
     * precomputed table (l1, l2 <= 4); 0 where the selection rules forbid it.
     */
    [[nodiscard]] f64 real_gaunt(int l1, int m1, int l2, int m2, int big_l, int big_m);

    /** Every one-centre entry of one packed ERI tensor, with its exact value. */
    struct OneCentrePatch {
        vec<u64> slots;  // packed indices, ascending
        vec<f64> values; // closed-form values, parallel to slots
        f64      evaluate_ms = 0.0;
    };

    /**
     * The one-centre entries of the packed tensor of a basis: per centre, every pair of
     * same-centre orbital pairs p <= q, at packed index p (2M - p + 1) / 2 + (q - p).
     * `pair_index_lut` is the row-major N x N (mu, nu) -> pair id table, `n_pairs` = M.
     * Atoms are spread over `threads` host threads (0 = effective_hardware_threads()).
     */
    [[nodiscard]] OneCentrePatch build_one_centre_patch(std::span<const i32> center_ids,
                                                        std::span<const i16> n, std::span<const i16> l,
                                                        std::span<const i16> m, std::span<const f64> zeta,
                                                        std::span<const i32> pair_index_lut, usize n_pairs,
                                                        usize threads = 0);

} // namespace fourier_sto

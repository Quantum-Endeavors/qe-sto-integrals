#pragma once

/*
 * Exact two-centre ERIs over Slater functions (doc/two-centre-exact.md).
 *
 * When the four STOs of (ab|cd) sit on exactly two atoms A and B, the integral is computed in
 * prolate spheroidal coordinates of the pair (xi, eta, phi; z axis A -> B) instead of by the
 * momentum-space contraction, whose truncation leaves these entries off by up to ~1e-6 Eh
 * (one-centre-density x two-centre-density "hybrid" integrals with tight cores are the worst):
 *
 *  - (AA|BB), (AA|AB), (AB|BB): the potential of the one-centre density is closed form (a
 *    finite multipole sum with incomplete-gamma radial parts); it is integrated against the
 *    other density on a 2D (xi, eta) grid, phi analytically.
 *  - (AB|AB): the Neumann expansion of 1/r12 in prolate coordinates. Each density is projected
 *    on Pbar_L^M(eta) and the xi1, xi2 double integral is split at xi1 = xi2.
 *  - Tight cores (zeta R > 200): an (AB| density around one is expanded about its nucleus into
 *    one-centre densities and takes the first route, on a grid graded towards the nuclei.
 *
 * The integrals are formed in the pair frame (real harmonics about A -> B, where phi separates)
 * and rotated to the molecule. Validated against gto-eri to ~1e-13 on water-,
 * CO- and heavy-atom-like test pairs (zeta up to 50000, n <= 7, f functions; tests/two_centre_refs.inc).
 *
 * Conventions are the pipeline's (one_centre_eri.hpp): normalized STOs N r^(n-1) e^(-zeta r)
 * Y_lm with real, orthonormal, Condon-Shortley-free harmonics (m > 0 cos, m < 0 sin). l <= 3:
 * an atom pair with any l > 3 function is skipped (counted), its entries keep the contraction's
 * values.
 */

#include "types.hpp"

#include <span>

namespace fourier_sto {

    /** Highest orbital angular momentum the two-centre code handles. */
    inline constexpr int kTwoCentreLmax = 3;

    /** Quadrature settings; the defaults are the validated ones. */
    struct TwoCentreOptions {
        usize eta_points   = 96; // Gauss-Legendre nodes in eta
        usize panel_points = 12; // Gauss-Legendre nodes per panel of the cumulative xi integral
        int   l_max        = 60; // highest Neumann L (<= the generated Q table's 100)
        usize threads      = 0;  // 0 = effective_hardware_threads()
    };

    struct TwoCentrePatch {
        vec<u64> slots;  // packed indices, ascending
        vec<f64> values; // exact values, parallel to slots
        f64      evaluate_ms   = 0.0;
        usize    atom_pairs    = 0; // atom pairs evaluated
        usize    skipped_pairs = 0; // atom pairs left to the contraction (an l > 3 function)
    };

    /**
     * Every two-centre slot of the packed tensor (canonical p <= q, all four orbitals on two
     * distinct centres) and its exact value. `center_coordinates` is [n_centers x 3] (bohr) in
     * the order of `center_ids`; the orbital arrays are indexed by orbital and name the centre
     * by id. Atom pairs are spread over `options.threads` host
     * threads; a pair that is a large part of the work uses all of them. The values do not depend on the threads.
     */
    [[nodiscard]] TwoCentrePatch build_two_centre_patch(
        std::span<const i32> orbital_center_ids, std::span<const i16> n, std::span<const i16> l,
        std::span<const i16> m, std::span<const f64> zeta, std::span<const i32> center_ids,
        std::span<const f64> center_coordinates, std::span<const i32> pair_index_lut, usize n_pairs,
        const TwoCentreOptions& options = {});

} // namespace fourier_sto

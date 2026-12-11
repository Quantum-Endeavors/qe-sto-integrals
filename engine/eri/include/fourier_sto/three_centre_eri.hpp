#pragma once

/*
 * Exact-potential three-centre ERIs over Slater functions (doc/three-centre-aa.md).
 *
 * When two orbitals of (ab|cd) sit on one atom A and the other two on two further, distinct
 * atoms B and C -- (AA|BC), or (BC|AA) in the packed order -- the potential of the one-centre
 * density phi_a phi_b is closed form (a finite multipole sum with incomplete-gamma radial
 * parts, as in two_centre_eri.hpp), so
 *
 *     (AA|BC) = int V_ab(r) phi_c(r) phi_d(r) d^3r
 *
 * is a three-centre integral of known functions. It is evaluated on a Becke multicentre grid
 * over A, B and C only (radial Gauss-Legendre panels in ln r, Gauss-Legendre x uniform-phi
 * angular product grid) and overwrites the momentum-space contraction, which leaves these
 * entries off by up to ~1e-2 when the A density is tight and ~1e-8 when the functions are
 * diffuse (the B-C pair density's single-centre expansions).
 *
 * Conventions are the pipeline's (one_centre_eri.hpp). l <= 4 on every atom: a triple with an
 * l > 4 function is skipped (counted), its entries keep the contraction's values.
 */

#include "types.hpp"

#include <memory>
#include <span>

namespace fourier_sto {

    class ThreeCentreDevice; // an evaluator on a GPU (three_centre_spec.hpp); see set_three_centre_device_factory

    /** Highest orbital angular momentum the three-centre code handles (the Gaunt table's). */
    inline constexpr int kThreeCentreLmax = 4;

    /** Quadrature settings; the defaults are the validated ones. */
    struct ThreeCentreOptions {
        // Validated against gto-eri (30 tight + 20 diffuse clusters, AA|BC <= 7e-13): becke 3 lets a
        // tight function leak into its neighbours' cells (2.5e-11), becke 5 has cell edges too sharp
        // for theta 48 (2.2e-10), theta 36 is short (2.4e-10).
        f64   radial_step      = 0.4;   // panel width in ln r (0.3 gives the same values to 1e-12, 25% more points)
        usize radial_order     = 12;    // Gauss-Legendre nodes per radial panel
        usize theta_points     = 48;    // Gauss-Legendre nodes in cos(theta); phi gets twice as many
        int   becke_iterations = 4;     // Becke's smoothing iterations of the cell function
        f64   prune_eps        = 1e-17; // > 0: fewer angular points at radii well inside a centre (see build_grid); 0 = off
        f64   screen           = 1e-20; // drop grid points where w |phi_c| |phi_d| (envelopes) is below
        usize threads          = 0;     // 0 = effective_hardware_threads() (host-side setup and gather)
        // Which entries are evaluated; the rest keep the contraction's values. An A shell pair u v
        // keeps them in a triple when every function involved (u, v and all of B's and C's) has
        // zeta <= keep_zeta and l_u + l_v <= keep_lsum: there the contraction at lmax 38 is
        // within 3.9e-12 of gto-eri over the reference dataset (0 = evaluate every pair). It is also
        // skipped when those functions all have zeta <= 16 and the bound max|V_uv| x max int
        // env_b env_c on its entries is below skip_bound (0 = no screening): only there do tiny
        // entries have a tiny contraction error (<= 3.8e-13 for |value| < 1e-12).
        f64   keep_zeta        = 4.0;
        int   keep_lsum        = 5;
        f64   skip_bound       = 0.0;
        vec<std::shared_ptr<ThreeCentreDevice>> devices; // GPU evaluators, one host thread each; none: the pass fails
    };

    struct ThreeCentrePatch {
        vec<u64> slots;  // packed indices, ascending
        vec<f64> values; // values, parallel to slots
        f64      evaluate_ms     = 0.0;
        usize    triples         = 0; // (A, {B, C}) atom triples evaluated
        usize    skipped_triples = 0; // left to the contraction (an l > 4 function)
        usize    grid_points     = 0; // grid points kept after screening, summed over triples
        usize    unselected_triples    = 0; // triples with no shell pair selected (left to the contraction)
        usize    shell_pairs_total     = 0; // A shell pairs over all candidate triples
        usize    shell_pairs_evaluated = 0; // ... of them evaluated
        usize    shell_pairs_screened  = 0; // ... dropped by skip_bound
        usize    shell_pairs_kept      = 0; // ... left to the contraction by keep_zeta / keep_lsum
        bool     device                = false;
    };

    /**
     * Every (AA|BC) slot of the packed tensor (A, B, C distinct atoms) and its value. Arguments
     * as build_two_centre_patch. Triples are spread over `options.devices` (one host thread each); with none the pass fails.
     */
    [[nodiscard]] ThreeCentrePatch build_three_centre_patch(
        std::span<const i32> orbital_center_ids, std::span<const i16> n, std::span<const i16> l,
        std::span<const i16> m, std::span<const f64> zeta, std::span<const i32> center_ids,
        std::span<const f64> center_coordinates, std::span<const i32> pair_index_lut, usize n_pairs,
        const ThreeCentreOptions& options = {});

    /**
     * A GPU evaluator for the drivers to install (fourier_sto/cuda/three_centre.hpp): the writer
     * calls make_three_centre_devices() before the contraction starts, so the evaluators' device
     * memory is taken before the contraction sizes its own. Without a factory, or when it makes
     * none, the pass fails (this engine has no CPU evaluator).
     */
    using ThreeCentreDeviceFactory = std::shared_ptr<ThreeCentreDevice> (*)();
    void set_three_centre_device_factory(ThreeCentreDeviceFactory factory);
    [[nodiscard]] vec<std::shared_ptr<ThreeCentreDevice>> make_three_centre_devices(usize count);

    /** Device evaluators the writer makes (each its own stream and memory budget). */
    inline constexpr usize kThreeCentreDeviceStreams = 3;

} // namespace fourier_sto

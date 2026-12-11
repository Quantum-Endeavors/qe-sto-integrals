#pragma once

/*
 * Tail samples: what the infinite-tail rule contracts.
 *
 * The cache's momentum axis is extended by the M tail nodes k_i of
 * tail_rule.hpp; row N_low + i of every canonical component holds the
 * 1/v_i^2-scaled radial transform R~(k_i) = R(k_i) / v_i^2 of exactly the
 * same retained channel the low band stores at its own nodes. Two sources:
 *
 *  - SAME-CENTRE components (global frame, no Becke switch): the product of
 *    two integer-n STOs on one centre has the finite exact transform
 *        value(c, k, j) = I(M_s; m_a, m_b) N_a N_b G_L J(n_a + n_b, L, alpha_a + alpha_b, k),
 *        J(n, L, beta, k) = int_0^inf r^n e^{-beta r} j_L(k r) dr
 *                         = Re[ (-i)^{L+1} sum_{m=0}^{L} i^m a_m(L+1/2) k^{-m-1} (n-m-1)! / (beta - i k)^{n-m} ],
 *    (the finite Hankel form of j_L and complex Laplace transforms; exact,
 *    n >= L + 2 always holds, and the terms decrease geometrically for
 *    k >= K so there is no cancellation), with G_L the polar projection
 *    integral the generator evaluates on its own Gauss-Legendre rule (exact
 *    for the polynomial integrand). exact_same_center_tail_samples evaluates
 *    these on the host; nothing numerical is involved beyond rounding.
 *
 *  - TWO-CENTRE (Becke-partitioned) components: no finite rational form
 *    exists; the generator's own projection + radial transform is run at the
 *    tail nodes on a refined radial grid (tail_radial_grid: the Bessel phase
 *    k_tail_max dr per 16-point panel is bounded, the low-band panelling is a
 *    lower bound, breakpoints are kept) — generator.hpp, the tail pass.
 *
 * Both write the same layout, so the contraction never distinguishes them.
 */

#include "ft_eri/cache_assembly.hpp"
#include "ft_eri/tail_rule.hpp"

#include <complex>
#include <cstdint>
#include <span>
#include <vector>

namespace ft_eri {

    /** J(n, L, beta, k) = int_0^inf r^n e^{-beta r} j_L(k r) dr, exact (n >= L + 1, beta > 0, k > 0). */
    [[nodiscard]] double sto_radial_transform(int n, int L, double beta, double k);

    /** G_L = int_{-1}^{1} Pbar_L^M Pbar_la^ma Pbar_lb^mb du on an n_u-point Gauss-Legendre rule (exact for n_u >= (L+la+lb)/2 + 1). */
    [[nodiscard]] double polar_projection_integral(int L, int M, int la, int ma, int lb, int mb, int n_u);

    struct ExactTailSamples {
        std::vector<int32_t> components;   // same-centre canonical components, ascending
        std::vector<size_t>  offsets;      // [n + 1] into values
        std::vector<double>  values;       // per component: [n_tail][n_values], the scaled tail rows
        double               host_ms = 0.0;
    };

    /** The exact tail rows of every same-centre canonical component (scaled by 1/v_i^2). */
    [[nodiscard]] ExactTailSamples exact_same_center_tail_samples(const PlanData& plan, const AssembledCache& assembled,
                                                                  const TailRule& rule);

    /**
     * The same exact evaluation at arbitrary momenta k_j with per-node factors
     * s_j (rows [j][n_values] per component): at the Filon nodes with s = 1 it
     * reproduces the low-band payload rows of the same-centre components, the
     * convention check of the evaluator (tests/tail_samples_check).
     */
    [[nodiscard]] ExactTailSamples exact_same_center_samples(const PlanData& plan, const AssembledCache& assembled,
                                                             std::span<const double> k_nodes, std::span<const double> scales);

    /**
     * The radial grid of one block for the tail pass: the block's own
     * segments ([0, R_AB] and [R_AB, r_max], or [0, r_max]) with at least the
     * low band's panel count per segment and enough panels that
     * k_tail_max x (panel width) <= phase_per_panel. Same Gauss-Legendre order.
     */
    [[nodiscard]] RadialGrid tail_radial_grid(const BlockGeometry& geometry, const NumericalOptions& options,
                                              double k_tail_max, double phase_per_panel);

} // namespace ft_eri

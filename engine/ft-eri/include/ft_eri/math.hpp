#pragma once

/*
 * Small host-side numerics shared by the layout builder, the generator's
 * constant tables and the tests: the panelled Gauss-Legendre radial grid of a
 * block (quadrature.py), the fully normalized Condon-Shortley-free associated
 * Legendre functions Pbar_l^m (legendre.py), and the Becke switch
 * (sto.becke_weight_from_distances). Gauss-Legendre nodes come from the
 * contractor's fourier_sto::gauss_legendre.
 */

#include <cmath>
#include <cstdint>
#include <vector>

namespace ft_eri {

    /**
     * |v| exactly as the original Python implementation's np.linalg.norm evaluates it for a
     * 3-vector on this platform (OpenBLAS ddot's remainder loop, compiled with
     * FMA contraction: sqrt(fma(z, z, fma(y, y, x * x)))). The format
     * deduplicates bond frames by exact equality of the unit direction
     * displacement / |displacement|, so the two generators must round the norm
     * identically or disagree on the frame count for exactly parallel bonds
     * (C20H42: 827 frames with this formula, 829 with a plain sum of squares).
     */
    [[nodiscard]] inline double norm3(const double* v) noexcept {
        return std::sqrt(std::fma(v[2], v[2], std::fma(v[1], v[1], v[0] * v[0])));
    }

    struct RadialGrid {
        std::vector<double> nodes;   // ascending within each panel, panels in order
        std::vector<double> weights;
        std::vector<double> edges;   // [n_panels + 1]
    };

    /**
     * quadrature.panelled_legendre_grid: `n_panels` panels of `order` nodes on
     * [start, stop], with every interior mandatory breakpoint a panel edge
     * (at least one panel per segment, the rest proportional to length).
     */
    [[nodiscard]] RadialGrid panelled_legendre_grid(double start, double stop, int n_panels, int order,
                                                    const std::vector<double>& mandatory_breakpoints);

    /**
     * legendre.normalized_legendre_table for one argument: table[l][m] =
     * Pbar_l^m(x), 0 <= m <= min(l, m_max), zero elsewhere; row-major
     * [lmax + 1][m_max + 1]. Stable diagonal-then-upward recurrence.
     */
    void normalized_legendre(int lmax, int m_max, double x, double* table);

    /** w_A of the Becke switch (component_slot 0) or w_B = 1 - w_A (slot 1). */
    [[nodiscard]] double becke_weight(double r_a, double r_b, double separation, int component_slot, int iterations);

} // namespace ft_eri

#pragma once

/*
 * Shared-pole rational Filon rule for the infinite momentum tail [K, inf).
 *
 * The low band [0, K] keeps its transformed Filon rule untouched; the tail is
 * integrated on one global rational coordinate (implementation brief, §5-6):
 *
 *   a^2 = K (sqrt(K^2 + beta_cap^2) - K),  C = K^2 + a^2,  eta = a^2 / C,
 *   v(k) = C / (k^2 + a^2),  k = K <-> v = 1,  k -> inf <-> v -> 0,
 *   chi(k) = sqrt(C) k / (k^2 + a^2) = sqrt(v (1 - eta v)).
 *
 * The map scale a balances the transformed poles of the exact one-centre
 * rational transforms (exponent sums 0..beta_cap) symmetrically about the
 * interpolation interval; it is a configurable rule parameter, not a physical
 * exponent, and enters every fingerprint.
 *
 * Nodes: the M-point Gaussian rule of the positive measure
 *   w0(v) dv = v^4 |dk/dv| dv = (sqrt(C)/2) v^(5/2) (1 - eta v)^(-1/2) dv on [0, 1]
 * (the zero-displacement, even-parity tail integral). It is NOT plain
 * Gauss-Jacobi: the smooth factor (1 - eta v)^(-1/2) is part of the measure.
 * Construction: a Newton-polished Gauss-Legendre seed in s = sqrt(v) (which
 * makes the seed integrand analytic on the closed interval), Stieltjes /
 * Lanczos with full reorthogonalization for the recurrence coefficients of
 * the orthonormal polynomials p_n, Sturm bisection + Newton for the roots of
 * p_M (the nodes), and g_i = 1 / sum_{n<M} p_n(v_i)^2 (the weights). Nodes are
 * stored in ASCENDING k (descending v), the cache's node-ordering convention.
 *
 * Interpolation: the scaled bilinear amplitude Bcal_lambda(v) =
 * B_lambda(k) / (v^4 chi^(lambda mod 2)) is interpolated on the shared nodes
 * by the cardinal polynomials L_i(v) = g_i sum_n p_n(v_i) p_n(v) (degree M-1).
 * The parity factor chi^(lambda mod 2) removes the factor k that every odd
 * Bessel-order amplitude carries (the radial transform R_l(k) is k^l times an
 * even function of k, and the coupling selects lambda = l + l' mod 2), so
 * that a polynomial in v (essentially 1/k^2) is never asked to represent a
 * square-root endpoint factor. The geometry-dependent weights
 *
 *   W_{i,lambda}(D) = int_K^inf v^4 chi^(lambda mod 2) L_i(v) j_lambda(kD) dk
 *                   = g_i sum_n p_n(v_i) mu_{n,lambda}(D),
 *   mu_{n,lambda}(D) = int_K^inf v^4 chi^(lambda mod 2) p_n(v) j_lambda(kD) dk,
 *
 * are evaluated once per unique centre distance by a two-piece scheme:
 * composite 16-point Gauss-Legendre on the real axis up to k_b (panels in v
 * for the polynomial, k-uniform sub-panels so the Bessel phase advances at
 * most phase_per_panel per sub-panel), and the exact contour deformation of
 * the remainder [k_b, inf) onto the vertical line k = k_b + i s/D on which
 * the spherical Hankel function h^(1)_lambda decays like e^{-s} and is given
 * by its exact finite form (DLMF 10.49.6), well conditioned because
 * k_b D >= (lambda_max + 1)^2. No inverse-power expansion, no exponential
 * integrals, no truncation of the half-line. At D = 0 the weights are exact:
 * W_{i,0}(0) = g_i, W_{i,lambda>0}(0) = 0.
 *
 * Contraction convention (brief §5.3): the cache stores the tail samples as
 * R~ = R(k_i) / v_i^2, so the existing bilinear algebra yields
 * B~_lambda(k_i) = B_lambda(k_i) / v_i^4, and the stored weights are the
 * parity-folded What_{i,lambda} = W_{i,lambda} / chi_i^(lambda mod 2):
 * T_lambda ~= sum_i What_{i,lambda} B~_lambda(k_i). One shared radial index,
 * no per-quartet solve, no M^2 contraction.
 *
 * Plain C++ (no CUDA); the device-side merge with the low-band moment table
 * lives in moments.hpp.
 */

#include "types.hpp"

#include <complex>
#include <span>
#include <string>
#include <vector>

namespace ft_eri {

    inline constexpr const char* kTailMethod = "shared-pole-rational-filon-v1";

    struct TailMap {
        double k_match  = 40.0; // K: the low band's k_max (matching point)
        double beta_cap = 70.0; // exponent-sum coverage the scale is balanced for
        double scale2   = 0.0;  // a^2; 0 selects default_scale2(k_match, beta_cap)

        [[nodiscard]] static double default_scale2(double k_match, double beta_cap) noexcept;
        [[nodiscard]] double a2() const noexcept;
        [[nodiscard]] double C() const noexcept { return k_match * k_match + a2(); }
        [[nodiscard]] double eta() const noexcept { return a2() / C(); }
        [[nodiscard]] double v_of_k(double k) const noexcept { return C() / (k * k + a2()); }
        [[nodiscard]] double k_of_v(double v) const noexcept;
        [[nodiscard]] double chi_of_k(double k) const noexcept;
        /** w0(v) = (sqrt(C)/2) v^(5/2) (1 - eta v)^(-1/2). */
        [[nodiscard]] double w0(double v) const noexcept;
    };

    struct TailRule {
        TailMap map;
        int     n_nodes = 0;
        int     n_seed  = 0;

        std::vector<double> v;   // nodes, descending (ascending k)
        std::vector<double> k;   // k(v_i), ascending
        std::vector<double> g;   // Gaussian weights of w0 = the zero-displacement weights
        std::vector<double> chi; // chi(k_i)
        std::vector<double> alpha;      // recurrence: p_{n+1} = ((v - alpha_n) p_n - beta_n p_{n-1}) / beta_{n+1}
        std::vector<double> beta;       // [n_nodes + 1], beta_0 = sqrt(mass), p_0 = 1 / beta_0
        std::vector<double> p_at_nodes; // [n][i] = p_n(v_i)

        [[nodiscard]] static TailRule make(const TailMap& map, int n_nodes, int n_seed = 400);

        /** p_0..p_{M-1} at v (real or complex). */
        void polynomials(double v, double* out) const noexcept;
        void polynomials(std::complex<double> v, std::complex<double>* out) const noexcept;
        /** L_i(v) for every i. */
        void cardinal(double v, double* out) const;

        /** The rule definition as canonical JSON (Python float repr), and its SHA-256. */
        [[nodiscard]] std::string canonical_json() const;
        [[nodiscard]] std::string sha256() const;
    };

    struct TailMomentOptions {
        double phase_per_panel = 6.283185307179586; // 2 pi of Bessel phase per 16-point real-axis sub-panel (tests: <= 1e-15 from pi/2)
        double v_panel         = 0.125;              // largest v-panel; halving toward v -> 0
        double s_max           = 64.0;               // contour extent in s = D Im(k): e^{-64}
        double k_break_factor  = 1.0;                // k_b = max(K, factor (lambda_max+1)^2 / D)
    };

    struct TailMomentStats {
        usize  real_points    = 0;
        usize  contour_points = 0;
        double k_break        = 0.0;
    };

    /** mu[n][lambda], row-major [n_nodes][lambda_max + 1], D > 0. */
    [[nodiscard]] std::vector<double> tail_moments(const TailRule& rule, double distance, int lambda_max,
                                                   const TailMomentOptions& options = {},
                                                   TailMomentStats*         stats   = nullptr);

    /**
     * What[i][lambda] (parity folded, the table the contraction uses), row-major
     * [n_nodes][lambda_max + 1]. D = 0 returns the exact specialization. With
     * `fold_parity = false` the unfolded W is returned (tests).
     */
    [[nodiscard]] std::vector<double> tail_weights(const TailRule& rule, double distance, int lambda_max,
                                                   const TailMomentOptions& options = {}, bool fold_parity = true,
                                                   TailMomentStats* stats = nullptr);

    /** [n_distances][n_nodes][lambda_max + 1], distances evaluated in parallel on the host. */
    [[nodiscard]] std::vector<double> tail_weight_table(const TailRule& rule, std::span<const double> distances,
                                                        int lambda_max, usize threads = 0,
                                                        const TailMomentOptions& options = {});

    /** The zero-displacement weights: g_i. */
    [[nodiscard]] std::vector<double> tail_zero_weights(const TailRule& rule);

    /** h^(1)_n(z) e^{-iz} for n = 0..n_max (the exact finite form; well conditioned for |z| >= n(n+1)/2). */
    void hankel1_phase_free(int n_max, std::complex<double> z, std::complex<double>* out);

    /** Newton-polished Gauss-Legendre nodes/weights on [-1, 1] (fourier_sto::gauss_legendre). */
    void tail_gauss_legendre(int order, std::vector<double>& nodes, std::vector<double>& weights);

} // namespace ft_eri

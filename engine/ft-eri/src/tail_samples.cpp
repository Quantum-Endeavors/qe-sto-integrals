#include "ft_eri/tail_samples.hpp"

#include "ft_eri/math.hpp"
#include "fourier_sto/filon.hpp"

#include <algorithm>
#include <chrono>
#include <span>
#include <cmath>
#include <stdexcept>

namespace ft_eri {

    using Complex = std::complex<double>;

    double sto_radial_transform(int n, int L, double beta, double k) {
        if (n < L + 1 || !(beta > 0.0) || !(k > 0.0)) {
            throw std::invalid_argument("sto_radial_transform needs n >= L + 1, beta > 0, k > 0");
        }
        // Re[ (-i)^{L+1} sum_m i^m a_m k^{-m-1} (n-m-1)! / (beta - i k)^{n-m} ], accumulated in
        // 80-bit long double: the L+1 terms decrease only geometrically (ratio
        // |beta - ik| / (k (n-m-1))) and their alternating phases cancel up to
        // ~3 digits for beta ~ 70, k ~ K, n ~ 12 in plain double.
        using LD  = long double;
        using LDC = std::complex<LD>;
        const LDC denominator{static_cast<LD>(beta), -static_cast<LD>(k)};
        const LD  inv_k = LD{1} / static_cast<LD>(k);
        LDC den_power = LDC{1} / denominator; // (beta - ik)^{-(n-m)} for m = 0 after the loop below
        for (int j = 1; j < n; ++j) den_power /= denominator;
        LD k_power   = inv_k; // k^{-m-1}
        LD factorial = 1;     // (n-m-1)!
        for (int j = 2; j <= n - 1; ++j) factorial *= static_cast<LD>(j);
        LD  a_m   = 1;
        LDC total = 0;
        for (int m = 0; m <= L; ++m) {
            if (m > 0) {
                a_m *= static_cast<LD>((L + m) * (L - m + 1)) / (LD{2} * static_cast<LD>(m));
                factorial /= static_cast<LD>(n - m);
                den_power *= denominator;
                k_power *= inv_k;
            }
            LDC i_m;
            switch (m & 3) {
                case 0: i_m = LDC{1, 0}; break;
                case 1: i_m = LDC{0, 1}; break;
                case 2: i_m = LDC{-1, 0}; break;
                default: i_m = LDC{0, -1}; break;
            }
            total += i_m * a_m * k_power * factorial * den_power;
        }
        LDC minus_i_pow;
        switch ((L + 1) & 3) {
            case 0: minus_i_pow = LDC{1, 0}; break;
            case 1: minus_i_pow = LDC{0, -1}; break;
            case 2: minus_i_pow = LDC{-1, 0}; break;
            default: minus_i_pow = LDC{0, 1}; break;
        }
        return static_cast<double>((minus_i_pow * total).real());
    }

    double sto_radial_transform_small_k(int n, int L, double beta, double k) {
        if (L < 0 || n < L + 1 || !(beta > 0.0) || !(k >= 0.0)) {
            throw std::invalid_argument("sto_radial_transform_small_k needs n >= L + 1, beta > 0, k >= 0");
        }
        const double rho    = std::hypot(beta, k);
        const double x      = beta / rho;
        const int    degree = n - 1 - L;
        // C_j^{(L+1)}(x) by its upward recurrence: 0 < x <= 1 and every term of the sequence is of
        // the size of the result, so nothing cancels.
        double previous = 0.0, gegenbauer = 1.0;
        for (int j = 1; j <= degree; ++j) {
            const double next = (2.0 * (j + L) * x * gegenbauer - (j + 2 * L) * previous) / j;
            previous          = gegenbauer;
            gegenbauer        = next;
        }
        double value = gegenbauer;
        for (int j = 1; j <= L; ++j) value *= 2.0 * j * (k / rho);
        for (int j = 2; j <= degree; ++j) value *= j;
        return value / std::pow(rho, n + 1);
    }

    double polar_projection_integral(int L, int M, int la, int ma, int lb, int mb, int n_u) {
        std::vector<double> u(static_cast<size_t>(n_u)), w(static_cast<size_t>(n_u));
        fourier_sto::gauss_legendre(static_cast<usize>(n_u), u, w);
        const int           lmax  = std::max({L, la, lb});
        const int           m_max = std::max({M, ma, mb});
        std::vector<double> table(static_cast<size_t>(lmax + 1) * static_cast<size_t>(m_max + 1));
        double              total = 0.0;
        for (int g = 0; g < n_u; ++g) {
            normalized_legendre(lmax, m_max, u[static_cast<size_t>(g)], table.data());
            const auto at = [&](int l, int m) { return table[static_cast<size_t>(l) * static_cast<size_t>(m_max + 1) + static_cast<size_t>(m)]; };
            total += w[static_cast<size_t>(g)] * at(L, M) * at(la, ma) * at(lb, mb);
        }
        return total;
    }

    ExactTailSamples exact_same_center_tail_samples(const PlanData& plan, const AssembledCache& assembled,
                                                    const TailRule& rule) {
        std::vector<double> scale(static_cast<size_t>(rule.n_nodes));
        for (size_t i = 0; i < scale.size(); ++i) scale[i] = 1.0 / (rule.v[i] * rule.v[i]);
        return exact_same_center_samples(plan, assembled, rule.k, scale);
    }

    ExactTailSamples exact_same_center_samples(const PlanData& plan, const AssembledCache& assembled,
                                               std::span<const double> k_nodes, std::span<const double> scale,
                                               RadialTransform transform) {
        if (k_nodes.size() != scale.size()) {
            throw std::invalid_argument("exact_same_center_samples: one scale per node");
        }
        const auto             start = std::chrono::steady_clock::now();
        const CanonicalLayout& canon = assembled.canonical;
        const GlobalLayout&    global = assembled.global;
        const int              n_u    = plan.options.projection_n_u_value();
        const size_t           n_tail = k_nodes.size();
        ExactTailSamples       out;
        out.offsets.push_back(0);

        for (size_t c = 0; c < canon.n_components(); ++c) {
            const size_t block = static_cast<size_t>(canon.component_block[c]);
            if (!global.block_same_center(block)) continue;
            const size_t            product_index = static_cast<size_t>(canon.block_product_offsets[block]) + static_cast<size_t>(canon.component_product[c]);
            const CanonicalProduct& product       = canon.products[product_index];
            const Shell&            shell_a       = canon.shells[static_cast<size_t>(product.shell_a)];
            const Shell&            shell_b       = canon.shells[static_cast<size_t>(product.shell_b)];
            const Signature&        signature     = canon.signatures[static_cast<size_t>(product.signature_id)];
            const int               n_values      = canon.component_n_values[c];
            const double            beta          = shell_a.alpha + shell_b.alpha;
            const double            norm          = shell_a.norm * shell_b.norm;
            const int               n_sum         = shell_a.n + shell_b.n;
            std::vector<double>     rows(n_tail * static_cast<size_t>(n_values), 0.0);
            for (const Channel& channel : signature.channels) {
                const int M = std::abs(channel.signed_order);
                for (int l = channel.l_begin, j = 0; l <= channel.l_end; l += channel.l_step, ++j) {
                    const double g_l = polar_projection_integral(l, M, shell_a.l, std::abs(product.m_a), shell_b.l,
                                                                 std::abs(product.m_b), n_u);
                    const double prefactor = channel.coefficient * norm * g_l;
                    for (size_t i = 0; i < n_tail; ++i) {
                        rows[i * static_cast<size_t>(n_values) + static_cast<size_t>(channel.value_offset + j)] =
                            prefactor * scale[i] * transform(n_sum, l, beta, k_nodes[i]);
                    }
                }
            }
            out.components.push_back(static_cast<int32_t>(c));
            out.values.insert(out.values.end(), rows.begin(), rows.end());
            out.offsets.push_back(out.values.size());
        }
        out.host_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        return out;
    }

    ExactTailSamples exact_same_center_low_samples(const PlanData& plan, const AssembledCache& assembled) {
        const std::vector<double> ones(assembled.n_low(), 1.0);
        return exact_same_center_samples(plan, assembled, assembled.grid.k, ones, sto_radial_transform_small_k);
    }

    RadialGrid tail_radial_grid(const BlockGeometry& geometry, const NumericalOptions& options, double k_tail_max,
                                double phase_per_panel) {
        const int order = options.radial_order_value();
        // Segments and the low band's own allocation (quadrature.panelled_legendre_grid's rule).
        std::vector<double> edges{0.0};
        if (geometry.separation > 0.0 && geometry.separation < geometry.r_max) edges.push_back(geometry.separation);
        edges.push_back(geometry.r_max);
        const size_t        n_segments = edges.size() - 1;
        std::vector<double> lengths(n_segments);
        double              total_length = 0.0;
        for (size_t s = 0; s < n_segments; ++s) {
            lengths[s] = edges[s + 1] - edges[s];
            total_length += lengths[s];
        }
        const int           base_panels = options.radial_panels_value();
        std::vector<int>    counts(n_segments, 1);
        {
            const int           remaining = base_panels - static_cast<int>(n_segments);
            std::vector<double> fractions(n_segments);
            int                 assigned = 0;
            for (size_t s = 0; s < n_segments; ++s) {
                fractions[s] = remaining * lengths[s] / total_length;
                counts[s] += static_cast<int>(std::floor(fractions[s]));
                assigned += static_cast<int>(std::floor(fractions[s]));
            }
            int left = remaining - assigned;
            while (left > 0) {
                size_t best = 0;
                double best_frac = -1.0;
                for (size_t s = 0; s < n_segments; ++s) {
                    const double frac = fractions[s] - std::floor(fractions[s]);
                    if (frac > best_frac) {
                        best_frac = frac;
                        best      = s;
                    }
                }
                counts[best] += 1;
                fractions[best] = std::floor(fractions[best]); // consumed
                --left;
            }
        }
        for (size_t s = 0; s < n_segments; ++s) {
            const int phase_panels = static_cast<int>(std::ceil(k_tail_max * lengths[s] / phase_per_panel));
            counts[s]              = std::max(counts[s], phase_panels);
        }
        std::vector<double> x, w;
        tail_gauss_legendre(order, x, w);
        RadialGrid grid;
        size_t     total_panels = 0;
        for (size_t s = 0; s < n_segments; ++s) total_panels += static_cast<size_t>(counts[s]);
        grid.nodes.reserve(total_panels * static_cast<size_t>(order));
        grid.weights.reserve(total_panels * static_cast<size_t>(order));
        grid.edges.reserve(total_panels + 1);
        grid.edges.push_back(0.0);
        for (size_t s = 0; s < n_segments; ++s) {
            for (int p = 0; p < counts[s]; ++p) {
                const double left  = edges[s] + lengths[s] * p / counts[s];
                const double right = edges[s] + lengths[s] * (p + 1) / counts[s];
                const double mid   = 0.5 * (left + right);
                const double half  = 0.5 * (right - left);
                for (int j = 0; j < order; ++j) {
                    grid.nodes.push_back(mid + half * x[static_cast<size_t>(j)]);
                    grid.weights.push_back(half * w[static_cast<size_t>(j)]);
                }
                grid.edges.push_back(right);
            }
        }
        return grid;
    }

} // namespace ft_eri

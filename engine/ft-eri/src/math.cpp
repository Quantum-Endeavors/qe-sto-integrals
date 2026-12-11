#include "ft_eri/math.hpp"

#include "fourier_sto/filon.hpp" // gauss_legendre

#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>
#include <set>
#include <stdexcept>

namespace ft_eri {

    namespace {

        /** quadrature._allocate_panels: one panel per segment, the rest proportional to length. */
        [[nodiscard]] std::vector<int> allocate_panels(const std::vector<double>& lengths, int total_panels) {
            const int n_segments = static_cast<int>(lengths.size());
            if (total_panels < n_segments) {
                throw std::invalid_argument("need at least " + std::to_string(n_segments)
                                            + " panels to preserve mandatory breakpoints; got "
                                            + std::to_string(total_panels));
            }
            std::vector<int> counts(static_cast<size_t>(n_segments), 1);
            const int        remaining = total_panels - n_segments;
            if (remaining == 0) {
                return counts;
            }
            const double        total = std::accumulate(lengths.begin(), lengths.end(), 0.0);
            std::vector<double> fractions(static_cast<size_t>(n_segments));
            std::vector<int>    extras(static_cast<size_t>(n_segments));
            int                 assigned = 0;
            for (int i = 0; i < n_segments; ++i) {
                fractions[static_cast<size_t>(i)] = static_cast<double>(remaining) * lengths[static_cast<size_t>(i)] / total;
                extras[static_cast<size_t>(i)]    = static_cast<int>(std::floor(fractions[static_cast<size_t>(i)]));
                counts[static_cast<size_t>(i)] += extras[static_cast<size_t>(i)];
                assigned += extras[static_cast<size_t>(i)];
            }
            int left = remaining - assigned;
            if (left > 0) {
                // np.argsort(-(fractions - extras)): descending remainder, index order on ties.
                std::vector<int> order(static_cast<size_t>(n_segments));
                std::iota(order.begin(), order.end(), 0);
                std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                    const double ra = fractions[static_cast<size_t>(a)] - extras[static_cast<size_t>(a)];
                    const double rb = fractions[static_cast<size_t>(b)] - extras[static_cast<size_t>(b)];
                    return ra > rb;
                });
                for (int i = 0; i < left; ++i) {
                    counts[static_cast<size_t>(order[static_cast<size_t>(i)])] += 1;
                }
            }
            return counts;
        }

    } // namespace

    RadialGrid panelled_legendre_grid(double start, double stop, int n_panels, int order,
                                      const std::vector<double>& mandatory_breakpoints) {
        if (!(stop > start)) {
            throw std::invalid_argument("quadrature interval must have positive length");
        }
        std::set<double> internal;
        for (const double value : mandatory_breakpoints) {
            if (start < value && value < stop) {
                internal.insert(value);
            }
        }
        std::vector<double> segment_edges{start};
        segment_edges.insert(segment_edges.end(), internal.begin(), internal.end());
        segment_edges.push_back(stop);
        std::vector<double> lengths(segment_edges.size() - 1);
        for (size_t i = 0; i + 1 < segment_edges.size(); ++i) {
            lengths[i] = segment_edges[i + 1] - segment_edges[i];
        }
        const std::vector<int> panel_counts = allocate_panels(lengths, n_panels);

        std::vector<double> base_nodes(static_cast<size_t>(order)), base_weights(static_cast<size_t>(order));
        fourier_sto::gauss_legendre(static_cast<size_t>(order), base_nodes, base_weights);

        RadialGrid grid;
        grid.edges.push_back(start);
        for (size_t segment = 0; segment + 1 < segment_edges.size(); ++segment) {
            const double left  = segment_edges[segment];
            const double right = segment_edges[segment + 1];
            const int    count = panel_counts[segment];
            // np.linspace(left, right, count + 1): left + i * step, last edge exactly right.
            const double step = (right - left) / static_cast<double>(count);
            std::vector<double> edges(static_cast<size_t>(count) + 1);
            for (int i = 0; i <= count; ++i) {
                edges[static_cast<size_t>(i)] = left + static_cast<double>(i) * step;
            }
            edges.back() = right;
            for (int panel = 0; panel < count; ++panel) {
                const double panel_left  = edges[static_cast<size_t>(panel)];
                const double panel_right = edges[static_cast<size_t>(panel) + 1];
                const double midpoint    = 0.5 * (panel_left + panel_right);
                const double half_width  = 0.5 * (panel_right - panel_left);
                for (int j = 0; j < order; ++j) {
                    grid.nodes.push_back(midpoint + half_width * base_nodes[static_cast<size_t>(j)]);
                    grid.weights.push_back(half_width * base_weights[static_cast<size_t>(j)]);
                }
                grid.edges.push_back(panel_right);
            }
        }
        return grid;
    }

    void normalized_legendre(int lmax, int m_max, double x, double* table) {
        if (lmax < 0) {
            throw std::invalid_argument("lmax must be non-negative");
        }
        m_max = std::min(m_max, lmax);
        const int    width     = m_max + 1;
        const double sin_theta = std::sqrt(std::max(0.0, 1.0 - x * x));
        for (int l = 0; l <= lmax; ++l) {
            for (int m = 0; m <= m_max; ++m) {
                table[static_cast<size_t>(l) * width + m] = 0.0;
            }
        }
        double pmm = 1.0 / std::sqrt(4.0 * std::numbers::pi);
        for (int m = 0; m <= m_max; ++m) {
            if (m > 0) {
                pmm = pmm * sin_theta * std::sqrt((2.0 * m + 1.0) / (2.0 * m));
            }
            table[static_cast<size_t>(m) * width + m] = pmm;
            if (m + 1 <= lmax) {
                double previous = pmm;
                double current  = std::sqrt(2.0 * m + 3.0) * x * pmm;
                table[static_cast<size_t>(m + 1) * width + m] = current;
                for (int degree = m + 2; degree <= lmax; ++degree) {
                    const double a      = std::sqrt((4.0 * degree * degree - 1.0) / (static_cast<double>(degree) * degree - static_cast<double>(m) * m));
                    const double a_prev = std::sqrt((4.0 * (degree - 1.0) * (degree - 1.0) - 1.0)
                                                    / ((degree - 1.0) * (degree - 1.0) - static_cast<double>(m) * m));
                    const double next = a * (x * current - previous / a_prev);
                    previous          = current;
                    current           = next;
                    table[static_cast<size_t>(degree) * width + m] = current;
                }
            }
        }
    }

    double becke_weight(double r_a, double r_b, double separation, int component_slot, int iterations) {
        double value = (r_a - r_b) / separation;
        value        = std::min(1.0, std::max(-1.0, value));
        for (int i = 0; i < iterations; ++i) {
            value = 0.5 * (3.0 * value - value * value * value);
        }
        const double weight_a = 0.5 * (1.0 - value);
        return component_slot == 0 ? weight_a : 1.0 - weight_a;
    }

} // namespace ft_eri

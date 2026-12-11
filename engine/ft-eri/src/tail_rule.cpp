#include "ft_eri/tail_rule.hpp"

#include "ft_eri/python_repr.hpp"
#include "ft_eri/sha256.hpp"
#include "fourier_sto/coupling_tables.hpp" // spherical_bessel
#include "fourier_sto/filon.hpp"           // gauss_legendre
#include "fourier_sto/threads.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <numbers>
#include <stdexcept>
#include <thread>

namespace ft_eri {

    using Complex = std::complex<double>;

    // ---------------------------------------------------------------- map ----

    double TailMap::default_scale2(double k_match, double beta_cap) noexcept {
        return k_match * (std::sqrt(k_match * k_match + beta_cap * beta_cap) - k_match);
    }

    double TailMap::a2() const noexcept {
        return scale2 > 0.0 ? scale2 : default_scale2(k_match, beta_cap);
    }

    double TailMap::k_of_v(double v) const noexcept {
        return std::sqrt(C() / v - a2());
    }

    double TailMap::chi_of_k(double k) const noexcept {
        return std::sqrt(C()) * k / (k * k + a2());
    }

    double TailMap::w0(double v) const noexcept {
        return 0.5 * std::sqrt(C()) * std::pow(v, 2.5) / std::sqrt(1.0 - eta() * v);
    }

    // ------------------------------------------------------ construction ----

    void tail_gauss_legendre(int order, std::vector<double>& nodes, std::vector<double>& weights) {
        nodes.assign(static_cast<usize>(order), 0.0);
        weights.assign(static_cast<usize>(order), 0.0);
        fourier_sto::gauss_legendre(static_cast<usize>(order), nodes, weights);
    }

    namespace {

        /** Recurrence coefficients of the orthonormal polynomials of the discrete measure (Lanczos, reorthogonalized). */
        void stieltjes(const std::vector<double>& v, const std::vector<double>& w, int n_terms,
                       std::vector<double>& alpha, std::vector<double>& beta) {
            const usize n = v.size();
            double      mass = 0.0;
            for (const double x : w) mass += x;
            std::vector<double> q(n), prev(n, 0.0), r(n);
            for (usize j = 0; j < n; ++j) q[j] = std::sqrt(w[j] / mass);
            std::vector<std::vector<double>> basis;
            alpha.assign(static_cast<usize>(n_terms), 0.0);
            beta.assign(static_cast<usize>(n_terms) + 1, 0.0);
            beta[0]       = std::sqrt(mass);
            double b_prev = 0.0;
            for (int m = 0; m < n_terms; ++m) {
                basis.push_back(q);
                double a = 0.0;
                for (usize j = 0; j < n; ++j) a += v[j] * q[j] * q[j];
                alpha[static_cast<usize>(m)] = a;
                for (usize j = 0; j < n; ++j) r[j] = (v[j] - a) * q[j] - b_prev * prev[j];
                for (int pass = 0; pass < 2; ++pass) {
                    for (const std::vector<double>& b : basis) {
                        double dot = 0.0;
                        for (usize j = 0; j < n; ++j) dot += b[j] * r[j];
                        for (usize j = 0; j < n; ++j) r[j] -= dot * b[j];
                    }
                }
                double norm = 0.0;
                for (usize j = 0; j < n; ++j) norm += r[j] * r[j];
                norm = std::sqrt(norm);
                if (!(norm > 0.0)) {
                    throw std::runtime_error("tail rule: the discrete measure cannot support this many nodes");
                }
                beta[static_cast<usize>(m) + 1] = norm;
                prev                            = q;
                for (usize j = 0; j < n; ++j) q[j] = r[j] / norm;
                b_prev = norm;
            }
        }

        /** Number of eigenvalues of the Jacobi matrix strictly below x (Sturm sequence). */
        [[nodiscard]] int sturm_count(const std::vector<double>& alpha, const std::vector<double>& beta, int m, double x) {
            int    count = 0;
            double q     = alpha[0] - x;
            if (q < 0.0) ++count;
            for (int n = 1; n < m; ++n) {
                const double b = beta[static_cast<usize>(n)];
                if (q == 0.0) q = std::numeric_limits<double>::min();
                q = alpha[static_cast<usize>(n)] - x - b * b / q;
                if (q < 0.0) ++count;
            }
            return count;
        }

        /** p_M(x) and p_M'(x) by the recurrence (orthonormal, p_0 = 1/beta_0). */
        void p_m_and_derivative(const std::vector<double>& alpha, const std::vector<double>& beta, int m, double x,
                                double& value, double& derivative) {
            double p_prev = 0.0, p = 1.0 / beta[0];
            double d_prev = 0.0, d = 0.0;
            for (int n = 0; n < m; ++n) {
                const double a  = alpha[static_cast<usize>(n)];
                const double b  = beta[static_cast<usize>(n)];
                const double bn = beta[static_cast<usize>(n) + 1];
                const double p_next = ((x - a) * p - b * p_prev) / bn;
                const double d_next = (p + (x - a) * d - b * d_prev) / bn;
                p_prev = p; p = p_next;
                d_prev = d; d = d_next;
            }
            value      = p;
            derivative = d;
        }

    } // namespace

    TailRule TailRule::make(const TailMap& map, int n_nodes, int n_seed) {
        if (!(map.k_match > 0.0) || !(map.beta_cap > 0.0) || !(map.a2() > 0.0)) {
            throw std::invalid_argument("tail map needs positive K, beta_cap and a^2");
        }
        if (n_nodes < 1 || n_nodes > 128) {
            throw std::invalid_argument("tail rule needs 1..128 nodes");
        }
        if (n_seed < 4 * n_nodes + 16) {
            throw std::invalid_argument("tail rule seed order is too small for this node count");
        }
        TailRule rule;
        rule.map     = map;
        rule.n_nodes = n_nodes;
        rule.n_seed  = n_seed;

        // Discrete measure: Gauss-Legendre in s = sqrt(v), v_j = s_j^2, weight 2 s_j w0(s_j^2) w_j.
        std::vector<double> x, w;
        tail_gauss_legendre(n_seed, x, w);
        std::vector<double> vj(static_cast<usize>(n_seed)), wj(static_cast<usize>(n_seed));
        for (int j = 0; j < n_seed; ++j) {
            const double s = 0.5 * (x[static_cast<usize>(j)] + 1.0);
            const double ws = 0.5 * w[static_cast<usize>(j)];
            vj[static_cast<usize>(j)] = s * s;
            wj[static_cast<usize>(j)] = 2.0 * s * map.w0(s * s) * ws;
        }
        stieltjes(vj, wj, n_nodes, rule.alpha, rule.beta);

        // Nodes: the roots of p_M, bisection on the Sturm count then Newton.
        const int m = n_nodes;
        std::vector<double> nodes(static_cast<usize>(m));
        for (int i = 0; i < m; ++i) {
            double lo = 0.0, hi = 1.0; // eigenvalues lie inside the support
            for (int it = 0; it < 200; ++it) {
                const double mid = 0.5 * (lo + hi);
                if (sturm_count(rule.alpha, rule.beta, m, mid) > i) hi = mid; else lo = mid;
                if (hi - lo <= 4.0 * std::numeric_limits<double>::epsilon() * std::max(hi, 1e-300)) break;
            }
            double root = 0.5 * (lo + hi);
            for (int it = 0; it < 4; ++it) {
                double value = 0.0, derivative = 0.0;
                p_m_and_derivative(rule.alpha, rule.beta, m, root, value, derivative);
                if (derivative == 0.0) break;
                const double step = value / derivative;
                root -= step;
                if (std::abs(step) <= std::numeric_limits<double>::epsilon() * root) break;
            }
            nodes[static_cast<usize>(i)] = root; // ascending v
        }
        // Store descending v (ascending k).
        rule.v.resize(static_cast<usize>(m));
        rule.k.resize(static_cast<usize>(m));
        rule.g.resize(static_cast<usize>(m));
        rule.chi.resize(static_cast<usize>(m));
        rule.p_at_nodes.assign(static_cast<usize>(m) * static_cast<usize>(m), 0.0);
        std::vector<double> p(static_cast<usize>(m));
        for (int i = 0; i < m; ++i) {
            const double vi = nodes[static_cast<usize>(m - 1 - i)];
            rule.v[static_cast<usize>(i)]   = vi;
            rule.k[static_cast<usize>(i)]   = map.k_of_v(vi);
            rule.chi[static_cast<usize>(i)] = map.chi_of_k(rule.k[static_cast<usize>(i)]);
            rule.polynomials(vi, p.data());
            double kernel = 0.0;
            for (int n = 0; n < m; ++n) {
                rule.p_at_nodes[static_cast<usize>(n) * static_cast<usize>(m) + static_cast<usize>(i)] = p[static_cast<usize>(n)];
                kernel += p[static_cast<usize>(n)] * p[static_cast<usize>(n)];
            }
            rule.g[static_cast<usize>(i)] = 1.0 / kernel;
        }
        for (int i = 1; i < m; ++i) {
            if (!(rule.k[static_cast<usize>(i)] > rule.k[static_cast<usize>(i - 1)])) {
                throw std::runtime_error("tail rule: nodes are not strictly ascending in k");
            }
        }
        if (!(rule.k.front() > map.k_match) || !(rule.v.front() < 1.0) || !(rule.v.back() > 0.0)) {
            throw std::runtime_error("tail rule: nodes left the open interval (K, inf)");
        }
        for (const double gi : rule.g) {
            if (!(gi > 0.0)) throw std::runtime_error("tail rule: a weight is not positive");
        }
        return rule;
    }

    void TailRule::polynomials(double x, double* out) const noexcept {
        double p_prev = 0.0, p = 1.0 / beta[0];
        for (int n = 0; n < n_nodes; ++n) {
            out[n] = p;
            const double p_next = ((x - alpha[static_cast<usize>(n)]) * p - beta[static_cast<usize>(n)] * p_prev)
                                  / beta[static_cast<usize>(n) + 1];
            p_prev = p;
            p      = p_next;
        }
    }

    void TailRule::polynomials(Complex x, Complex* out) const noexcept {
        Complex p_prev = 0.0, p = 1.0 / beta[0];
        for (int n = 0; n < n_nodes; ++n) {
            out[n] = p;
            const Complex p_next = ((x - alpha[static_cast<usize>(n)]) * p - beta[static_cast<usize>(n)] * p_prev)
                                   / beta[static_cast<usize>(n) + 1];
            p_prev = p;
            p      = p_next;
        }
    }

    void TailRule::cardinal(double x, double* out) const {
        std::vector<double> p(static_cast<usize>(n_nodes));
        polynomials(x, p.data());
        const usize m = static_cast<usize>(n_nodes);
        for (usize i = 0; i < m; ++i) {
            double sum = 0.0;
            for (usize n = 0; n < m; ++n) sum += p_at_nodes[n * m + i] * p[n];
            out[i] = g[i] * sum;
        }
    }

    std::string TailRule::canonical_json() const {
        // sorted keys, Python separators (",", ":"), Python float repr — the
        // same canonical form the plan's definition hash uses.
        std::string s = "{";
        s += "\"beta_cap\":" + python_float_repr(map.beta_cap);
        s += ",\"k_match\":" + python_float_repr(map.k_match);
        s += ",\"method\":\"" + std::string{kTailMethod} + "\"";
        s += ",\"n_nodes\":" + std::to_string(n_nodes);
        s += ",\"n_seed\":" + std::to_string(n_seed);
        s += ",\"scale2\":" + python_float_repr(map.a2());
        s += "}";
        return s;
    }

    std::string TailRule::sha256() const {
        return Sha256::hex(canonical_json());
    }

    // ------------------------------------------------------------ Hankel ----

    void hankel1_phase_free(int n_max, Complex z, Complex* out) {
        const Complex inv = 1.0 / z;
        for (int n = 0; n <= n_max; ++n) {
            Complex total = 0.0;
            Complex power = 1.0;
            double  a     = 1.0; // a_m(n + 1/2) = (n+m)! / (2^m m! (n-m)!), built by ratio
            for (int m = 0; m <= n; ++m) {
                if (m > 0) a *= static_cast<double>((n + m) * (n - m + 1)) / (2.0 * m);
                Complex i_m = 1.0;
                switch (m & 3) {
                    case 0: i_m = Complex{1.0, 0.0}; break;
                    case 1: i_m = Complex{0.0, 1.0}; break;
                    case 2: i_m = Complex{-1.0, 0.0}; break;
                    default: i_m = Complex{0.0, -1.0}; break;
                }
                total += i_m * a * power;
                power *= inv;
            }
            Complex minus_i_pow = 1.0; // (-i)^(n+1)
            switch ((n + 1) & 3) {
                case 0: minus_i_pow = Complex{1.0, 0.0}; break;
                case 1: minus_i_pow = Complex{0.0, -1.0}; break;
                case 2: minus_i_pow = Complex{-1.0, 0.0}; break;
                default: minus_i_pow = Complex{0.0, 1.0}; break;
            }
            out[n] = minus_i_pow * inv * total;
        }
    }

    // ----------------------------------------------------------- moments ----

    namespace {

        constexpr int kPanelOrder = 16;

        struct Quadrature {
            std::vector<double> points;
            std::vector<double> weights;
        };

        /** Real-axis points on [K, k_b]: v-panels (halving toward 0), k-uniform phase-limited sub-panels. */
        [[nodiscard]] Quadrature real_axis_quadrature(const TailMap& map, double k_b, double distance,
                                                      const TailMomentOptions& options) {
            Quadrature q;
            const double K = map.k_match;
            if (k_b <= K) return q;
            const double        v_b = map.v_of_k(k_b);
            std::vector<double> edges{1.0};
            double              v = 1.0;
            while (true) {
                const double step = v > 2.0 * options.v_panel - 1e-15 ? options.v_panel : 0.5 * v;
                const double next = v - step;
                if (next <= v_b * (1.0 + 1e-12) || step < 1e-9) {
                    edges.push_back(v_b);
                    break;
                }
                edges.push_back(next);
                v = next;
            }
            std::vector<double> x, w;
            tail_gauss_legendre(kPanelOrder, x, w);
            for (usize e = 0; e + 1 < edges.size(); ++e) {
                const double v_hi = edges[e], v_lo = edges[e + 1];
                const double k_lo = v_hi < 1.0 ? map.k_of_v(v_hi) : K;
                const double k_hi = map.k_of_v(v_lo);
                const int n_sub = std::max(1, static_cast<int>(std::ceil(distance * (k_hi - k_lo) / options.phase_per_panel)));
                for (int sub = 0; sub < n_sub; ++sub) {
                    const double lo   = k_lo + (k_hi - k_lo) * sub / n_sub;
                    const double hi   = k_lo + (k_hi - k_lo) * (sub + 1) / n_sub;
                    const double mid  = 0.5 * (lo + hi);
                    const double half = 0.5 * (hi - lo);
                    for (int j = 0; j < kPanelOrder; ++j) {
                        q.points.push_back(mid + half * x[static_cast<usize>(j)]);
                        q.weights.push_back(half * w[static_cast<usize>(j)]);
                    }
                }
            }
            return q;
        }

        /** Contour points on s in [0, s_max]: geometrically growing panels. */
        [[nodiscard]] Quadrature contour_quadrature(double s_max) {
            Quadrature q;
            const double        all_edges[] = {0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0};
            std::vector<double> edges;
            for (const double e : all_edges) {
                if (e <= s_max + 1e-12) edges.push_back(e);
            }
            std::vector<double> x, w;
            tail_gauss_legendre(kPanelOrder, x, w);
            for (usize e = 0; e + 1 < edges.size(); ++e) {
                const double mid  = 0.5 * (edges[e] + edges[e + 1]);
                const double half = 0.5 * (edges[e + 1] - edges[e]);
                for (int j = 0; j < kPanelOrder; ++j) {
                    q.points.push_back(mid + half * x[static_cast<usize>(j)]);
                    q.weights.push_back(half * w[static_cast<usize>(j)]);
                }
            }
            return q;
        }

    } // namespace

    std::vector<double> tail_moments(const TailRule& rule, double distance, int lambda_max,
                                     const TailMomentOptions& options, TailMomentStats* stats) {
        if (!(distance > 0.0)) {
            throw std::invalid_argument("tail_moments: D must be positive (D = 0 is the exact g_i rule)");
        }
        if (lambda_max < 0) {
            throw std::invalid_argument("tail_moments: lambda_max must be non-negative");
        }
        const TailMap& map      = rule.map;
        const usize    m        = static_cast<usize>(rule.n_nodes);
        const usize    n_orders = static_cast<usize>(lambda_max) + 1;
        const double   C        = map.C();
        const double   a2       = map.a2();
        const double   sqrt_c   = std::sqrt(C);
        std::vector<double> mu(m * n_orders, 0.0);

        const double k_b = std::max(map.k_match, options.k_break_factor * static_cast<double>((lambda_max + 1) * (lambda_max + 1)) / distance);

        // ---- real axis ----
        const Quadrature     real = real_axis_quadrature(map, k_b, distance, options);
        std::vector<double>  p(m), bessel(n_orders);
        for (usize q = 0; q < real.points.size(); ++q) {
            const double k   = real.points[q];
            const double w   = real.weights[q];
            const double den = k * k + a2;
            const double v   = C / den;
            const double chi = sqrt_c * k / den;
            const double v4  = v * v * v * v;
            rule.polynomials(v, p.data());
            fourier_sto::spherical_bessel(static_cast<usize>(lambda_max), k * distance, bessel);
            for (usize n = 0; n < m; ++n) {
                const double f_even = w * v4 * p[n];
                const double f_odd  = f_even * chi;
                double*      row    = mu.data() + n * n_orders;
                for (usize lambda = 0; lambda < n_orders; ++lambda) {
                    row[lambda] += (lambda & 1 ? f_odd : f_even) * bessel[lambda];
                }
            }
        }

        // ---- contour: k = k_b + i s / D,  int_{k_b}^inf f(k) j_l(kD) dk = Re[(i/D) int_0^inf f(k) h1_l(kD) ds] ----
        const Quadrature     contour = contour_quadrature(options.s_max);
        std::vector<Complex> pc(m), hank(n_orders);
        const Complex        phase_kb = std::exp(Complex{0.0, k_b * distance});
        for (usize q = 0; q < contour.points.size(); ++q) {
            const double  s   = contour.points[q];
            const double  ws  = contour.weights[q];
            const Complex kc{k_b, s / distance};
            const Complex z{k_b * distance, s};
            const Complex den = kc * kc + a2;
            const Complex v   = C / den;
            const Complex chi = sqrt_c * kc / den;
            const Complex v4  = v * v * v * v;
            rule.polynomials(v, pc.data());
            hankel1_phase_free(lambda_max, z, hank.data());
            const Complex factor = Complex{0.0, 1.0} / distance * ws * phase_kb * std::exp(-s);
            for (usize n = 0; n < m; ++n) {
                const Complex f_even = factor * v4 * pc[n];
                const Complex f_odd  = f_even * chi;
                double*       row    = mu.data() + n * n_orders;
                for (usize lambda = 0; lambda < n_orders; ++lambda) {
                    row[lambda] += ((lambda & 1 ? f_odd : f_even) * hank[lambda]).real();
                }
            }
        }
        if (stats != nullptr) {
            stats->real_points    = real.points.size();
            stats->contour_points = contour.points.size();
            stats->k_break        = k_b;
        }
        return mu;
    }

    std::vector<double> tail_weights(const TailRule& rule, double distance, int lambda_max,
                                     const TailMomentOptions& options, bool fold_parity, TailMomentStats* stats) {
        if (distance < 0.0) {
            throw std::invalid_argument("tail_weights: negative distance");
        }
        const usize m        = static_cast<usize>(rule.n_nodes);
        const usize n_orders = static_cast<usize>(lambda_max) + 1;
        std::vector<double> weights(m * n_orders, 0.0);
        if (distance == 0.0) {
            for (usize i = 0; i < m; ++i) weights[i * n_orders] = rule.g[i];
            if (stats != nullptr) *stats = TailMomentStats{};
            return weights;
        }
        const std::vector<double> mu = tail_moments(rule, distance, lambda_max, options, stats);
        for (usize i = 0; i < m; ++i) {
            double* out = weights.data() + i * n_orders;
            for (usize n = 0; n < m; ++n) {
                const double factor = rule.g[i] * rule.p_at_nodes[n * m + i];
                const double* row   = mu.data() + n * n_orders;
                for (usize lambda = 0; lambda < n_orders; ++lambda) out[lambda] += factor * row[lambda];
            }
            if (fold_parity) {
                for (usize lambda = 1; lambda < n_orders; lambda += 2) out[lambda] /= rule.chi[i];
            }
        }
        return weights;
    }

    std::vector<double> tail_weight_table(const TailRule& rule, std::span<const double> distances, int lambda_max,
                                          usize threads, const TailMomentOptions& options) {
        const usize m        = static_cast<usize>(rule.n_nodes);
        const usize n_orders = static_cast<usize>(lambda_max) + 1;
        const usize per      = m * n_orders;
        std::vector<double> table(distances.size() * per);
        if (threads == 0) {
            threads = fourier_sto::effective_hardware_threads();
        }
        threads = std::min<usize>(threads, std::max<usize>(1, distances.size()));
        std::vector<std::thread> pool;
        std::exception_ptr       failure;
        std::mutex               failure_mutex;
        for (usize t = 0; t < threads; ++t) {
            pool.emplace_back([&, t] {
                try {
                    for (usize d = t; d < distances.size(); d += threads) {
                        const std::vector<double> w = tail_weights(rule, distances[d], lambda_max, options);
                        std::copy(w.begin(), w.end(), table.begin() + static_cast<std::ptrdiff_t>(d * per));
                    }
                } catch (...) {
                    const std::lock_guard<std::mutex> lock(failure_mutex);
                    failure = std::current_exception();
                }
            });
        }
        for (std::thread& worker : pool) worker.join();
        if (failure) std::rethrow_exception(failure);
        return table;
    }

    std::vector<double> tail_zero_weights(const TailRule& rule) {
        return rule.g;
    }

} // namespace ft_eri

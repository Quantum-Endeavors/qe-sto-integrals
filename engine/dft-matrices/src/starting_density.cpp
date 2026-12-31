#include "sto_dft/starting_density.hpp"

#include "fourier_sto/one_centre_eri.hpp"
#include "sto_dft/packed_eri.hpp"
#include "sto_dft/x2c.hpp"

#include <cblas.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace sto_dft {

    namespace {

        constexpr f64   kDensityTolerance = 1e-8;
        constexpr int   kMaxIterations    = 200;
        constexpr usize kDiisLength       = 8;

        /** Square row-major matrices, all of one size. */
        struct Dense {
            usize    n;
            vec<f64> a;

            explicit Dense(usize size) : n(size), a(size * size, 0.0) { }
            f64&       operator()(usize i, usize j) { return a[i * n + j]; }
            const f64& operator()(usize i, usize j) const { return a[i * n + j]; }
        };

        Dense product(const Dense& a, const Dense& b, bool transpose_a = false, bool transpose_b = false) {
            Dense     c(a.n);
            const int n = static_cast<int>(a.n);
            cblas_dgemm(CblasRowMajor, transpose_a ? CblasTrans : CblasNoTrans, transpose_b ? CblasTrans : CblasNoTrans, n, n, n,
                        1.0, a.a.data(), n, b.a.data(), n, 0.0, c.a.data(), n);
            return c;
        }

        /** Eigenvalues (ascending) and eigenvectors (columns) of a symmetric matrix: cyclic Jacobi. */
        std::pair<vec<f64>, Dense> eigen(Dense a) {
            const usize n = a.n;
            Dense       v(n);
            for (usize i = 0; i < n; ++i) v(i, i) = 1.0;
            const f64 scale = std::max(1e-300, std::inner_product(a.a.begin(), a.a.end(), a.a.begin(), 0.0));
            for (int sweep = 0; sweep < 100; ++sweep) {
                f64 off = 0.0;
                for (usize i = 0; i < n; ++i)
                    for (usize j = 0; j < i; ++j) off += a(i, j) * a(i, j);
                if (off <= 1e-30 * scale) break;
                for (usize p = 0; p < n; ++p)
                    for (usize q = p + 1; q < n; ++q) {
                        if (a(p, q) == 0.0) continue;
                        const f64 theta = (a(q, q) - a(p, p)) / (2.0 * a(p, q));
                        const f64 t     = std::copysign(1.0, theta) / (std::abs(theta) + std::hypot(theta, 1.0));
                        const f64 c = 1.0 / std::hypot(t, 1.0), s = t * c;
                        for (usize k = 0; k < n; ++k)
                            a(k, p) = c * a(k, p) - s * std::exchange(a(k, q), s * a(k, p) + c * a(k, q));
                        for (usize k = 0; k < n; ++k)
                            a(p, k) = c * a(p, k) - s * std::exchange(a(q, k), s * a(p, k) + c * a(q, k));
                        for (usize k = 0; k < n; ++k)
                            v(k, p) = c * v(k, p) - s * std::exchange(v(k, q), s * v(k, p) + c * v(k, q));
                    }
            }
            vec<usize> order(n);
            std::iota(order.begin(), order.end(), usize{0});
            std::ranges::sort(order, {}, [&](usize i) { return a(i, i); });
            vec<f64> values(n);
            Dense    vectors(n);
            for (usize k = 0; k < n; ++k) {
                values[k] = a(order[k], order[k]);
                for (usize i = 0; i < n; ++i) vectors(i, k) = v(i, order[k]);
            }
            return {std::move(values), std::move(vectors)};
        }

        /** DIIS over the Fock matrices of one atom. */
        class Diis {
          public:
            Dense extrapolate(const Dense& fock, const Dense& error) {
                history_.emplace_back(fock, error);
                if (history_.size() > kDiisLength) history_.pop_front();
                const usize m = history_.size(), size = m + 1;
                // [ <e_i|e_j> 1; 1 0 ] [c; l] = [0; 1], by elimination with pivoting
                vec<f64>  a(size * (size + 1), 0.0);
                const auto at = [&](usize i, usize j) -> f64& { return a[i * (size + 1) + j]; };
                f64        largest = 0.0;
                for (usize i = 0; i < m; ++i)
                    for (usize j = 0; j < m; ++j) {
                        const vec<f64>&x = history_[i].second.a, &y = history_[j].second.a;
                        at(i, j) = std::inner_product(x.begin(), x.end(), y.begin(), 0.0);
                        largest  = std::max(largest, std::abs(at(i, j)));
                    }
                if (largest == 0.0) return fock;
                for (usize i = 0; i < m; ++i) {
                    for (usize j = 0; j < m; ++j) at(i, j) /= largest;
                    at(i, m) = at(m, i) = 1.0;
                }
                at(m, size) = 1.0;
                for (usize c = 0; c < size; ++c) {
                    usize pivot = c;
                    for (usize r = c + 1; r < size; ++r)
                        if (std::abs(at(r, c)) > std::abs(at(pivot, c))) pivot = r;
                    if (std::abs(at(pivot, c)) < 1e-14) { // the history has become linearly dependent
                        history_.erase(history_.begin(), history_.end() - 1);
                        return fock;
                    }
                    for (usize j = 0; j <= size; ++j) std::swap(at(c, j), at(pivot, j));
                    for (usize r = 0; r < size; ++r) {
                        if (r == c) continue;
                        const f64 f = at(r, c) / at(c, c);
                        for (usize j = c; j <= size; ++j) at(r, j) -= f * at(c, j);
                    }
                }
                Dense out(fock.n);
                for (usize i = 0; i < m; ++i)
                    cblas_daxpy(static_cast<int>(out.a.size()), at(i, size) / at(i, i), history_[i].first.a.data(), 1,
                                out.a.data(), 1);
                return out;
            }

          private:
            std::deque<std::pair<Dense, Dense>> history_;
        };

        /** Electrons in s, p, d and f shells of the free atoms' ground states, H to Rn. */
        constexpr i32 kConfiguration[][4] = {
            {1, 0, 0, 0}, {2, 0, 0, 0},
            {3, 0, 0, 0}, {4, 0, 0, 0}, {4, 1, 0, 0}, {4, 2, 0, 0}, {4, 3, 0, 0}, {4, 4, 0, 0}, {4, 5, 0, 0}, {4, 6, 0, 0},
            {5, 6, 0, 0}, {6, 6, 0, 0}, {6, 7, 0, 0}, {6, 8, 0, 0}, {6, 9, 0, 0}, {6, 10, 0, 0}, {6, 11, 0, 0}, {6, 12, 0, 0},
            {7, 12, 0, 0}, {8, 12, 0, 0}, {8, 12, 1, 0}, {8, 12, 2, 0}, {8, 12, 3, 0}, {7, 12, 5, 0}, {8, 12, 5, 0}, {8, 12, 6, 0}, {8, 12, 7, 0},
            {8, 12, 8, 0}, {7, 12, 10, 0}, {8, 12, 10, 0}, {8, 13, 10, 0}, {8, 14, 10, 0}, {8, 15, 10, 0}, {8, 16, 10, 0}, {8, 17, 10, 0},
            {8, 18, 10, 0},
            {9, 18, 10, 0}, {10, 18, 10, 0}, {10, 18, 11, 0}, {10, 18, 12, 0}, {9, 18, 14, 0}, {9, 18, 15, 0}, {10, 18, 15, 0}, {9, 18, 17, 0},
            {9, 18, 18, 0}, {8, 18, 20, 0}, {9, 18, 20, 0}, {10, 18, 20, 0}, {10, 19, 20, 0}, {10, 20, 20, 0}, {10, 21, 20, 0}, {10, 22, 20, 0},
            {10, 23, 20, 0}, {10, 24, 20, 0},
            {11, 24, 20, 0}, {12, 24, 20, 0}, {12, 24, 21, 0}, {12, 24, 21, 1}, {12, 24, 20, 3}, {12, 24, 20, 4}, {12, 24, 20, 5}, {12, 24, 20, 6},
            {12, 24, 20, 7}, {12, 24, 21, 7}, {12, 24, 21, 8}, {12, 24, 20, 10}, {12, 24, 20, 11}, {12, 24, 20, 12}, {12, 24, 20, 13},
            {12, 24, 20, 14}, {12, 24, 21, 14}, {12, 24, 22, 14}, {12, 24, 23, 14}, {12, 24, 24, 14}, {12, 24, 25, 14}, {12, 24, 26, 14},
            {12, 24, 27, 14}, {11, 24, 29, 14}, {11, 24, 30, 14}, {12, 24, 30, 14}, {12, 25, 30, 14}, {12, 26, 30, 14}, {12, 27, 30, 14},
            {12, 28, 30, 14}, {12, 29, 30, 14}, {12, 30, 30, 14},
        };

        /** Functions with one l and m. The Fock matrix of a spherical atom does not mix them with the others. */
        struct Channel {
            int        l, m;
            vec<usize> index;
        };

        vec<Channel> channels(std::span<const fourier_sto::Sto> functions) {
            vec<Channel> out;
            for (usize i = 0; i < functions.size(); ++i) {
                const auto same = [&](const Channel& c) { return c.l == functions[i].l && c.m == functions[i].m; };
                auto       at   = std::ranges::find_if(out, same);
                if (at == out.end()) at = out.insert(out.end(), {functions[i].l, functions[i].m, {}});
                at->index.push_back(i);
            }
            return out;
        }

        /**
         * Electrons per function m of each l: fixed, because filling the lowest orbitals of all makes the atoms with open d
         * and f shells jump between two states. What a basis without the functions for a shell cannot hold goes to the others.
         */
        std::array<f64, 5> electrons_by_l(int element, const vec<Channel>& all) {
            std::array<f64, 5> capacity{}, out{};
            for (const Channel& c : all) capacity[static_cast<usize>(c.l)] = 2.0 * (2.0 * c.l + 1.0) * static_cast<f64>(c.index.size());
            f64 left = 0.0;
            for (usize l = 0; l < 4; ++l) {
                const f64 wanted = kConfiguration[element - 1][l];
                out[l]           = std::min(wanted, capacity[l]);
                left += wanted - out[l];
            }
            for (usize l = 0; l < out.size(); ++l) {
                const f64 more = std::min(left, capacity[l] - out[l]);
                out[l] += more;
                left -= more;
                out[l] /= 2.0 * static_cast<f64>(l) + 1.0;
            }
            return out;
        }

        Dense block(const Dense& a, const vec<usize>& index) {
            Dense out(index.size());
            for (usize i = 0; i < out.n; ++i)
                for (usize j = 0; j < out.n; ++j) out(i, j) = a(index[i], index[j]);
            return out;
        }

        void place(const Dense& part, const vec<usize>& index, Dense& a) {
            for (usize i = 0; i < part.n; ++i)
                for (usize j = 0; j < part.n; ++j) a(index[i], index[j]) = part(i, j);
        }

        /** Free-atom density from its S, core Hamiltonian and packed two-electron integrals. */
        Dense atomic_density(const Dense& overlap, const Dense& core, vec<f64> eri, int element, const vec<Channel>& all) {
            const usize              n         = overlap.n;
            const std::array<f64, 5> electrons = electrons_by_l(element, all);
            Dense                    x(n); // S^(-1/2)
            for (const Channel& c : all) {
                auto [s, u] = eigen(block(overlap, c.index));
                if (!(s.front() > 1e-10)) throw std::runtime_error("the basis functions of one atom are linearly dependent");
                Dense scaled = u;
                for (usize i = 0; i < u.n; ++i)
                    for (usize k = 0; k < u.n; ++k) scaled(i, k) /= std::sqrt(s[k]);
                place(product(scaled, u, false, true), c.index, x);
            }

            EriSource source{n, [&](u64 first, std::span<f64> out) { std::copy_n(eri.data() + first, out.size(), out.data()); }};
            const auto two_electron = make_host_coulomb_exchange(source);

            Dense fock = core, density(n), j(n), k(n);
            Diis  diis;
            for (int it = 0; it < kMaxIterations; ++it) {
                const Dense previous = density;
                for (const Channel& c : all) {
                    const Dense x_c = block(x, c.index), f_c = block(fock, c.index);
                    const Dense orbitals = product(x_c, eigen(product(x_c, product(f_c, x_c))).second);
                    Dense       weighted = orbitals;
                    f64         left     = electrons[static_cast<usize>(c.l)];
                    for (usize m = 0; m < orbitals.n; ++m) {
                        const f64 taken = std::min(left, 2.0);
                        left -= taken;
                        for (usize i = 0; i < orbitals.n; ++i) weighted(i, m) *= taken;
                    }
                    place(product(weighted, orbitals, false, true), c.index, density);
                }
                f64 change = 0.0;
                for (usize i = 0; i < density.a.size(); ++i) change = std::max(change, std::abs(density.a[i] - previous.a[i]));
                if (change < kDensityTolerance) break;
                two_electron->build(density.a, j.a, k.a);
                for (usize i = 0; i < fock.a.size(); ++i) fock.a[i] = core.a[i] + j.a[i] - 0.5 * k.a[i];
                const Dense fds   = product(fock, product(density, overlap));
                Dense       error = fds;
                for (usize a = 0; a < n; ++a)
                    for (usize b = 0; b < n; ++b) error(a, b) -= fds(b, a);
                fock = diis.extrapolate(fock, product(x, product(error, x)));
            }
            return density; // not converged is still a usable start
        }

        struct InverseDistance {
            f64 value = 0.0, gradients = 0.0; // <a| 1/r |b>, <grad a| 1/r |grad b>
        };

        /** On the functions' own nucleus. */
        InverseDistance inverse_distance(const fourier_sto::Sto& a, const fourier_sto::Sto& b) {
            if (a.l != b.l || a.m != b.m) return {};
            const auto log_norm = [](const fourier_sto::Sto& f) {
                return (f.n + 0.5) * std::log(2.0 * f.zeta) - 0.5 * std::lgamma(2.0 * f.n + 1.0);
            };
            const f64  norm   = log_norm(a) + log_norm(b), p = std::log(a.zeta + b.zeta);
            const auto moment = [&](int k) { return std::exp(norm + std::lgamma(k + 1.0) - (k + 1) * p); }; // of r^k exp(-(a + b) r)
            const int  k      = a.n + b.n - 1;
            // int r R_a' R_b' + l (l + 1) R_a R_b / r dr; without the last moment, infinite, for two s functions with n = 1
            const f64 lowest = (a.n - 1) * (b.n - 1) + a.l * (a.l + 1);
            return {moment(k), a.zeta * b.zeta * moment(k) - ((a.n - 1) * b.zeta + (b.n - 1) * a.zeta) * moment(k - 1)
                                   + (lowest > 0.0 ? lowest * moment(k - 2) : 0.0)};
        }

    } // namespace

    vec<f64> starting_density(const Molecule& molecule, const Basis& basis, std::span<const f64> overlap,
                              std::span<const f64> kinetic, std::optional<f64> speed_of_light) {
        if (!basis.slater) throw std::invalid_argument("the starting density needs a Slater basis");
        const usize total = static_cast<usize>(basis.size());
        if (overlap.size() != total * total || kinetic.size() != total * total)
            throw std::invalid_argument("S or T has the wrong size");
        struct Atom {
            int                   element;
            vec<usize>            index;
            vec<fourier_sto::Sto> functions;
            Dense                 density{0};
        };
        vec<Atom> atoms(static_cast<usize>(molecule.atoms()));
        for (usize a = 0; a < atoms.size(); ++a) {
            atoms[a].element = molecule.elements[a];
            if (atoms[a].element < 1 || atoms[a].element > static_cast<int>(std::size(kConfiguration)))
                throw std::invalid_argument("the starting density covers the elements H to Rn");
        }
        for (usize i = 0; i < total; ++i) {
            Atom&      atom = atoms[static_cast<usize>(basis.atom[i])];
            const i32* q    = basis.quantum.data() + 3 * i;
            atom.index.push_back(i);
            atom.functions.push_back({q[0], q[1], q[2], basis.zeta[i]});
        }
        const auto same = [](const Atom& a, const Atom& b) {
            return a.element == b.element
                   && std::ranges::equal(a.functions, b.functions, [](const fourier_sto::Sto& x, const fourier_sto::Sto& y) {
                          return x.n == y.n && x.l == y.l && x.m == y.m && x.zeta == y.zeta;
                      });
        };
        vec<f64> density(total * total, 0.0);
        for (usize a = 0; a < atoms.size(); ++a) {
            Atom&       atom = atoms[a];
            const usize n    = atom.index.size();
            if (n == 0) continue;
            const auto twin = std::find_if(atoms.begin(), atoms.begin() + static_cast<i64>(a),
                                           [&](const Atom& other) { return same(atom, other); });
            if (twin != atoms.begin() + static_cast<i64>(a)) {
                atom.density = twin->density;
            } else {
                Dense s(n), h(n), t(n), v(n), w(n);
                for (usize i = 0; i < n; ++i)
                    for (usize j = 0; j < n; ++j) {
                        const usize at = atom.index[i] * total + atom.index[j];
                        s(i, j)        = overlap[at];
                        t(i, j)        = kinetic[at];
                        const InverseDistance inverse = inverse_distance(atom.functions[i], atom.functions[j]);
                        v(i, j)                       = -atom.element * inverse.value;
                        w(i, j)                       = -atom.element * inverse.gradients;
                        h(i, j)                       = t(i, j) + v(i, j);
                    }
                if (speed_of_light) h.a = x2c_hamiltonian({s.a, t.a, v.a, w.a, *speed_of_light});
                const u64 pairs = pair_index(n, 0);
                vec<f64>  eri(pair_index(pairs, 0));
#pragma omp parallel for schedule(dynamic)
                for (i64 i = 0; i < static_cast<i64>(n); ++i)
                    for (usize ij = pair_index(static_cast<u64>(i), 0), j = 0; j <= static_cast<usize>(i); ++j, ++ij)
                        for (usize k = 0, kl = 0; k < n && kl <= ij; ++k)
                            for (usize l = 0; l <= k && kl <= ij; ++l, ++kl)
                                eri[pair_index(ij, kl)] = fourier_sto::one_centre_eri(
                                    atom.functions[static_cast<usize>(i)], atom.functions[j], atom.functions[k], atom.functions[l]);
                atom.density = atomic_density(s, h, std::move(eri), atom.element, channels(atom.functions));
            }
            for (usize i = 0; i < n; ++i)
                for (usize j = 0; j < n; ++j) density[atom.index[i] * total + atom.index[j]] = atom.density(i, j);
        }
        return density;
    }

} // namespace sto_dft

/* The reference implementation of ExchangeForces: one orbital product after the other. */

#include "sto_dft/exchange_forces.hpp"

#include "host_grid.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>

namespace sto_dft {

    Orbitals occupied_orbitals(std::span<const f64> density) {
        const usize n = static_cast<usize>(std::lround(std::sqrt(static_cast<f64>(density.size()))));
        if (n * n != density.size()) throw std::invalid_argument("the density matrix has the wrong size");
        vec<f64> diagonal(n);
        f64      scale = 0.0;
        for (usize i = 0; i < n; ++i) scale = std::max(scale, diagonal[i] = 0.5 * density[i * n + i]);
        vec<vec<f64>> columns;
        while (columns.size() < n) {
            const usize pivot = static_cast<usize>(std::ranges::max_element(diagonal) - diagonal.begin());
            if (diagonal[pivot] <= kOrbitalCutoff * scale) break;
            const f64 root = std::sqrt(diagonal[pivot]);
            vec<f64>  c(n);
            for (usize i = 0; i < n; ++i) {
                c[i] = 0.5 * density[i * n + pivot];
                for (const auto& earlier : columns) c[i] -= earlier[i] * earlier[pivot];
                c[i] /= root;
                diagonal[i] -= c[i] * c[i];
            }
            diagonal[pivot] = 0.0;
            columns.push_back(std::move(c));
        }
        if (std::ranges::min(diagonal) < -1e-8 * scale) throw std::invalid_argument("the density matrix is not positive");
        Orbitals out{columns.size(), vec<f64>(n * columns.size())};
        for (usize o = 0; o < out.count; ++o)
            for (usize i = 0; i < n; ++i) out.coefficients[i * out.count + o] = columns[o][i];
        return out;
    }

    namespace {

        class HostExchangeForces final : public ExchangeForces {
          public:
            HostExchangeForces(ForceSetup setup, const Interaction& interaction) :
                atoms_(static_cast<usize>(setup.molecule.atoms())), engine_(std::move(setup.basis)),
                coulomb_(make_host_coulomb_grid(setup.molecule, setup.grid, interaction)),
                field_(setup.grid, engine_.basis(), setup.cutoff, false, 1) { }

            ExchangeGradient build(std::span<const f64> density) override {
                const Orbitals c    = occupied_orbitals(density);
                const usize    size = field_.grid.size(), n = static_cast<usize>(engine_.basis().size());
                if (density.size() != n * n) throw std::invalid_argument("the density matrix has the wrong size");
                vec<f64> psi(size * c.count, 0.0), q(size * c.count, 0.0);
                for_each_batch([&](usize b, std::span<const i32> active, HostWorkspace& ws) {
                    gather(c, active, ws.block);
                    multiply(CblasNoTrans, field_.plan.points(b), c.count, active.size(), 1.0, ws.phi[0].data(), active.size(),
                             ws.block.data(), 0.0, psi.data() + field_.plan.start[b] * c.count);
                });

                ExchangeGradient out{0.0, vec<f64>(3 * atoms_, 0.0)};
                vec<f64>         product(size), potential(size);
                for (usize i = 0; i < c.count; ++i)
                    for (usize j = 0; j <= i; ++j) {
                        for (usize p = 0; p < size; ++p) product[p] = psi[p * c.count + i] * psi[p * c.count + j];
                        coulomb_->build(product, potential);
                        for (usize p = 0; p < size; ++p) {
                            out.energy -= (i == j ? 1.0 : 2.0) * field_.grid.weights[p] * product[p] * potential[p];
                            q[p * c.count + i] += potential[p] * psi[p * c.count + j];
                            if (i != j) q[p * c.count + j] += potential[p] * psi[p * c.count + i];
                        }
                    }

                for_each_batch([&](usize b, std::span<const i32> active, HostWorkspace& ws) {
                    const usize k = active.size(), points = field_.plan.points(b), first = field_.plan.start[b];
                    gather(c, active, ws.block);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, static_cast<int>(points), static_cast<int>(k),
                                static_cast<int>(c.count), 1.0, q.data() + first * c.count, static_cast<int>(c.count),
                                ws.block.data(), static_cast<int>(c.count), 0.0, ws.work.data(), static_cast<int>(k));
                    vec<f64> mine(3 * atoms_, 0.0);
                    for (usize p = 0, t = 0; p < points; ++p)
                        for (usize j = 0; j < k; ++j, ++t) {
                            const usize atom = static_cast<usize>(engine_.basis().atom[static_cast<usize>(active[j])]);
                            const f64   v    = 4.0 * field_.grid.weights[first + p] * ws.work[t];
                            for (usize d = 0; d < 3; ++d) mine[3 * atom + d] += v * ws.phi[d + 1][t];
                        }
#pragma omp critical(sto_dft_exchange_forces)
                    std::ranges::transform(out.gradient, mine, out.gradient.begin(), std::plus{});
                });
                return out;
            }

          private:
            /** work(batch, its functions, their values), in parallel. */
            template<typename Work>
            void for_each_batch(Work&& work) const {
#pragma omp parallel
                {
                    HostWorkspace ws(field_.plan.max_active);
#pragma omp for schedule(dynamic)
                    for (i64 bb = 0; bb < static_cast<i64>(field_.plan.batches()); ++bb) {
                        const usize b = static_cast<usize>(bb);
                        if (field_.plan.functions(b) == 0) continue;
                        engine_.evaluate_basis(field_, b, ws);
                        work(b, field_.plan.indices(b), ws);
                    }
                }
            }

            static void gather(const Orbitals& c, std::span<const i32> active, vec<f64>& out) {
                out.resize(std::max(out.size(), active.size() * c.count));
                for (usize i = 0; i < active.size(); ++i)
                    std::copy_n(c.coefficients.data() + static_cast<usize>(active[i]) * c.count, c.count, out.data() + i * c.count);
            }

            usize                        atoms_;
            HostGridEngine               engine_;
            std::unique_ptr<CoulombGrid> coulomb_;
            HostField                    field_;
        };

    } // namespace

    std::unique_ptr<ExchangeForces> make_host_exchange_forces(ForceSetup setup, const Interaction& interaction) {
        return std::make_unique<HostExchangeForces>(std::move(setup), interaction);
    }

} // namespace sto_dft

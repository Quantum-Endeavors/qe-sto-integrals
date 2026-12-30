/*
 * The reference implementation of GridPotential. Per batch of points, with Phi the values and G_x,y,z
 * the gradients of the functions that reach it (rows = points):
 *
 *   rho = rowsum((Phi D) o Phi),  grad rho = 2 rowsum((Phi D) o G),  tau = 1/2 sum_d rowsum((G_d D) o G_d)
 *   V  += A + A^T,  A = Phi^T M + 1/4 sum_d G_d^T (w vtau o G_d),
 *   M   = w (1/2 vrho Phi + flux . G),  flux = 2 vsigma grad rho.
 *
 * With two spins this is done for each, and flux_a = 2 vsigma_aa grad rho_a + vsigma_ab grad rho_b. VV10 depends on
 * the total density only: its matrix is the same for both.
 */

#include "sto_dft/grid_potential.hpp"

#include "host_grid.hpp"

#include <algorithm>
#include <functional>
#include <numeric>
#include <stdexcept>

namespace sto_dft {

    namespace {

        class HostGridPotential final : public GridPotential {
          public:
            HostGridPotential(GridSetup setup, std::shared_ptr<const Functional> functional) :
                engine_(std::move(setup.basis)), functional_(std::move(functional)), coulomb_(std::move(setup.coulomb)),
                semilocal_(std::move(setup.semilocal), engine_.basis(), setup.cutoff, true, functional_->spins()) {
                if (functional_->has_vv10()) {
                    if (!setup.nonlocal || setup.nonlocal->size() == 0) throw std::invalid_argument("this functional needs the nonlocal grid");
                    nonlocal_ = std::make_unique<HostField>(std::move(setup.nonlocal), engine_.basis(), setup.cutoff, false, 1);
                }
            }

            GridEnergies build(std::span<const f64> density, std::span<f64> potential) override {
                std::ranges::fill(potential, 0.0);
                GridEnergies energies;
                const bool   meta = functional_->needs_tau();
                const usize  spins = semilocal_.spins, nn = density.size() / spins;
                engine_.evaluate_density(semilocal_, density, meta);
                functional_->evaluate(semilocal_.rho, semilocal_.sigma, semilocal_.tau, semilocal_.exc, semilocal_.vrho,
                                      semilocal_.vsigma, semilocal_.vtau);
                semilocal_.compute_flux();
                energies.semilocal = integrate(semilocal_, true);
                energies.electrons = integrate(semilocal_, false);
                if (coulomb_) {
                    vec<f64>& v = coulomb_potential_;
                    vec<f64>  rho(semilocal_.grid.size());
                    v.resize(rho.size());
                    for (usize p = 0; p < rho.size(); ++p) rho[p] = semilocal_.total_density(p);
                    coulomb_->build(rho, v);
                    for (usize p = 0; p < v.size(); ++p) {
                        energies.coulomb += 0.5 * semilocal_.grid.weights[p] * rho[p] * v[p];
                        for (usize s = 0; s < spins; ++s) semilocal_.vrho[p * spins + s] += v[p];
                    }
                }
                for (usize s = 0; s < spins; ++s) assemble(semilocal_, s, meta, of_spin(potential, spins, s));
                if (nonlocal_) {
                    vec<f64> matrix(nn, 0.0);
                    engine_.evaluate_density(*nonlocal_, spins == 1 ? density : total_density(density, spins), false);
                    engine_.nonlocal_correlation(*nonlocal_, *functional_);
                    energies.nonlocal = integrate(*nonlocal_, true);
                    assemble(*nonlocal_, 0, false, matrix);
                    for (usize i = 0; i < potential.size(); ++i) potential[i] += matrix[i % nn];
                }
                return energies;
            }

            [[nodiscard]] GridFields fields(bool nonlocal) const override {
                const HostField& f = nonlocal ? *nonlocal_ : semilocal_;
                const usize      size = f.grid.size();
                GridFields       out{vec<f64>(size), vec<f64>(3 * size, 0.0), f.exc, vec<GridChannel>(f.spins), {}};
                if (!nonlocal) out.coulomb = coulomb_potential_;
                for (usize p = 0; p < size; ++p) out.rho[p] = f.total_density(p);
                for (usize s = 0; s < f.spins; ++s) {
                    GridChannel& c = out.channels[s];
                    for (usize i = 0; i < 3 * size; ++i) out.gradient[i] += f.gradient[3 * s * size + i];
                    c.flux.assign(f.at(f.flux, s, 0), f.at(f.flux, s, 0) + 3 * size);
                    c.vrho.resize(size);
                    for (usize p = 0; p < size; ++p) c.vrho[p] = f.vrho[p * f.spins + s] - (out.coulomb.empty() ? 0.0 : out.coulomb[p]);
                    if (nonlocal || !functional_->needs_tau()) continue;
                    c.vtau.resize(size);
                    for (usize p = 0; p < size; ++p) c.vtau[p] = f.vtau[p * f.spins + s];
                }
                return out;
            }

            void one_electron(std::span<f64> overlap, std::span<f64> kinetic) override {
                HostField& f = semilocal_;
                std::ranges::fill(f.flux, 0.0);
                std::ranges::fill(f.vrho, 1.0);
                std::ranges::fill(f.vtau, 0.0);
                std::ranges::fill(overlap, 0.0);
                assemble(f, 0, false, overlap);
                std::ranges::fill(f.vrho, 0.0);
                std::ranges::fill(f.vtau, 1.0);
                std::ranges::fill(kinetic, 0.0);
                assemble(f, 0, true, kinetic);
            }

            [[nodiscard]] usize functions() const noexcept override { return static_cast<usize>(engine_.basis().size()); }
            [[nodiscard]] usize device_bytes() const noexcept override {
                return semilocal_.bytes() + (nonlocal_ ? nonlocal_->bytes() : 0);
            }

          private:
            static f64 integrate(const HostField& f, bool energy) {
                f64 sum = 0.0;
                for (usize p = 0; p < f.grid.size(); ++p) sum += f.grid.weights[p] * f.total_density(p) * (energy ? f.exc[p] : 1.0);
                return sum;
            }

            /** potential += the matrix of one spin. */
            void assemble(const HostField& f, usize spin, bool with_tau, std::span<f64> potential) const {
                const usize n = static_cast<usize>(engine_.basis().size());
                vec<f64>    half(n * n, 0.0);
#pragma omp parallel
                {
                    HostWorkspace ws(f.plan.max_active);
                    vec<f64>  mine(n * n, 0.0);
#pragma omp for schedule(dynamic)
                    for (i64 bb = 0; bb < static_cast<i64>(f.plan.batches()); ++bb) {
                        const usize b = static_cast<usize>(bb), k = f.plan.functions(b), points = f.plan.points(b);
                        const usize first = f.plan.start[b];
                        if (k == 0) continue;
                        const auto active = f.plan.indices(b);
                        engine_.evaluate_basis(f, b, ws);
                        for (usize p = 0, t = 0; p < points; ++p) {
                            const usize q  = first + p;
                            const f64   w  = f.grid.weights[q];
                            const f64   v0 = 0.5 * w * f.vrho[q * f.spins + spin];
                            const f64*  g  = f.at(f.flux, spin, q);
                            for (usize j = 0; j < k; ++j, ++t)
                                ws.work[t] = v0 * ws.phi[0][t]
                                             + w * (g[0] * ws.phi[1][t] + g[1] * ws.phi[2][t] + g[2] * ws.phi[3][t]);
                        }
                        multiply(CblasTrans, k, k, points, 1.0, ws.phi[0].data(), k, ws.work.data(), 0.0, ws.block.data());
                        for (int d = 1; with_tau && d < 4; ++d) {
                            for (usize p = 0, t = 0; p < points; ++p) {
                                const f64 v = 0.25 * f.grid.weights[first + p] * f.vtau[(first + p) * f.spins + spin];
                                for (usize j = 0; j < k; ++j, ++t) ws.work[t] = v * ws.phi[d][t];
                            }
                            multiply(CblasTrans, k, k, points, 1.0, ws.phi[d].data(), k, ws.work.data(), 1.0, ws.block.data());
                        }
                        for (usize i = 0; i < k; ++i)
                            for (usize j = 0; j < k; ++j)
                                mine[static_cast<usize>(active[i]) * n + static_cast<usize>(active[j])] += ws.block[i * k + j];
                    }
#pragma omp critical(sto_dft_assemble)
                    std::ranges::transform(half, mine, half.begin(), std::plus{});
                }
                for (usize i = 0; i < n; ++i)
                    for (usize j = 0; j < n; ++j) potential[i * n + j] += half[i * n + j] + half[j * n + i];
            }

            HostGridEngine                    engine_;
            std::shared_ptr<const Functional> functional_;
            std::unique_ptr<CoulombGrid>      coulomb_;
            vec<f64>                          coulomb_potential_;
            HostField                         semilocal_;
            std::unique_ptr<HostField>        nonlocal_;
        };

    } // namespace

    std::unique_ptr<GridPotential> make_host_grid_potential(GridSetup setup, std::shared_ptr<const Functional> functional) {
        return std::make_unique<HostGridPotential>(std::move(setup), std::move(functional));
    }

} // namespace sto_dft

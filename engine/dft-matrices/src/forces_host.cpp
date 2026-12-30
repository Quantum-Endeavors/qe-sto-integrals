/* The reference implementation of GridForces; the formulas are in force_math.hpp. */

#include "sto_dft/force_math.hpp"
#include "sto_dft/forces.hpp"

#include "host_grid.hpp"

#include <algorithm>
#include <functional>
#include <stdexcept>

namespace sto_dft {

    namespace {

        class HostGridForces final : public GridForces {
          public:
            HostGridForces(ForceSetup setup, std::shared_ptr<const Functional> functional) :
                molecule_(std::move(setup.molecule)), engine_(std::move(setup.basis)), functional_(std::move(functional)),
                nuclei_(nuclear_potential(molecule_, *setup.grid)),
                field_(setup.grid, engine_.basis(), setup.cutoff, false, 1) {
                if (functional_->has_vv10()) {
                    if (!setup.nonlocal) throw std::invalid_argument("this functional needs the nonlocal grid");
                    nonlocal_ = std::make_unique<HostField>(std::move(setup.nonlocal), engine_.basis(), setup.cutoff, false, 1);
                }
            }

            GridGradient build(std::span<const f64> density, const GridFields& semilocal, const GridFields* nonlocal) override {
                HostField&  f    = field_;
                const usize size = f.grid.size();
                vec<f64> potential = semilocal.coulomb;
                if (potential.empty()) {
                    potential.resize(size);
                    make_host_coulomb_grid(molecule_, f.owner)->build(semilocal.rho, potential);
                }
                std::ranges::transform(potential, nuclei_, potential.begin(), std::plus{});

                const usize  values = 3 * static_cast<usize>(molecule_.atoms());
                GridGradient out{vec<f64>(values, 0.0), vec<f64>(values, 0.0)};
                for (usize s = 0; s < semilocal.channels.size(); ++s)
                    add_functions(f, semilocal.channels[s], of_spin(density, semilocal.channels.size(), s), potential, out);
                add_nuclear_field_gradient(molecule_, f.grid, semilocal.gradient, out.electrostatic);
                vec<f64> energy(size);
                std::ranges::transform(semilocal.exc, semilocal.rho, energy.begin(), std::multiplies{});
                add_weight_gradient_host(molecule_, f.grid, energy, out.functional);
                if (nonlocal_) add_nonlocal(total_density(density, semilocal.channels.size()), *nonlocal, out);
                return out;
            }

            vec<f64> nuclear_operators(std::span<const f64> p, std::span<const f64> q) override {
                return nuclear_operator_gradient(
                    molecule_, field_.grid, nuclei_, p, q,
                    [this](const GridChannel& channel, std::span<const f64> density, std::span<f64> gradient, vec<f64>& of_point) {
                        GridGradient out{vec<f64>(gradient.size(), 0.0), vec<f64>(gradient.size(), 0.0)};
                        add_functions(field_, channel, density, {}, out, &of_point);
                        std::ranges::transform(gradient, out.functional, gradient.begin(), std::plus{});
                    });
            }

          private:
            void add_nonlocal(std::span<const f64> density, const GridFields& fields, GridGradient& out) {
                const HostField& f = *nonlocal_;
                const usize size = f.grid.size();
                const f64   beta = vv10_beta(functional_->vv10_b());
                add_functions(f, fields.channels[0], density, {}, out);
                // a point's weight counts in its own energy and in that of every other point
                vec<f64> energy(size, 0.0);
                for (usize p = 0; p < size; ++p)
                    if (fields.rho[p] > kVv10DensityFloor) energy[p] = fields.rho[p] * (2.0 * fields.exc[p] - beta);
                add_weight_gradient_host(molecule_, f.grid, energy, out.functional);

                // the points of different atoms move against each other
                vec<Vv10Point> point(size);
                vec<f64>       charge(size, 0.0);
                for (usize p = 0; p < size; ++p) {
                    if (!(fields.rho[p] > kVv10DensityFloor)) continue;
                    const f64* g     = fields.gradient.data() + 3 * p;
                    const f64  sigma = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
                    point[p]  = vv10_point(fields.rho[p], sigma, functional_->vv10_b(), functional_->vv10_c());
                    charge[p] = f.grid.weights[p] * fields.rho[p];
                }
#pragma omp parallel
                {
                    vec<f64> mine(out.functional.size(), 0.0);
#pragma omp for schedule(dynamic, 64)
                    for (i64 pp = 0; pp < static_cast<i64>(size); ++pp) {
                        const usize p = static_cast<usize>(pp);
                        if (charge[p] == 0.0) continue;
                        const f64* r      = f.grid.points.data() + 3 * p;
                        f64        sum[3] = {};
                        for (usize q = 0; q < size; ++q) {
                            if (charge[q] == 0.0) continue;
                            const f64* s = f.grid.points.data() + 3 * q;
                            const f64  d[3] = {r[0] - s[0], r[1] - s[1], r[2] - s[2]};
                            const f64  slope = vv10_pair_slope(d[0] * d[0] + d[1] * d[1] + d[2] * d[2], point[p].w0, point[p].k,
                                                               point[q].w0, point[q].k, charge[q]);
                            for (int e = 0; e < 3; ++e) sum[e] += slope * d[e];
                        }
                        for (usize e = 0; e < 3; ++e) mine[3 * static_cast<usize>(f.grid.origin.atom(p)) + e] += charge[p] * sum[e];
                    }
#pragma omp critical(sto_dft_forces)
                    std::ranges::transform(out.functional, mine, out.functional.begin(), std::plus{});
                }
            }

            /**
             * The motion of every function and, for the functional, of the points, for one density and the derivatives
             * with respect to it. No potential: no electrostatics. With `of_point` (points x 3) the points stay where they
             * are and the sum over the functions is added there.
             */
            void add_functions(const HostField& f, const GridChannel& channel, std::span<const f64> density,
                               std::span<const f64> potential, GridGradient& out, vec<f64>* of_point = nullptr) const {
                const usize values = out.functional.size();
#pragma omp parallel
                {
                    HostWorkspace ws(f.plan.max_active);
                    vec<f64>      product[4];
                    for (auto& x : product) x.resize(kHostBatch * f.plan.max_active);
                    GridGradient mine{vec<f64>(values, 0.0), vec<f64>(values, 0.0)};
#pragma omp for schedule(dynamic)
                    for (i64 b = 0; b < static_cast<i64>(f.plan.batches()); ++b)
                        add_batch(f, static_cast<usize>(b), channel, density, potential, ws, product, mine, of_point);
#pragma omp critical(sto_dft_forces)
                    {
                        std::ranges::transform(out.electrostatic, mine.electrostatic, out.electrostatic.begin(), std::plus{});
                        std::ranges::transform(out.functional, mine.functional, out.functional.begin(), std::plus{});
                    }
                }
            }

            void add_batch(const HostField& f, usize b, const GridChannel& channel, std::span<const f64> density,
                           std::span<const f64> potential, HostWorkspace& ws, vec<f64> (&product)[4], GridGradient& out,
                           vec<f64>* of_point) const {
                const usize k = f.plan.functions(b), points = f.plan.points(b);
                if (k == 0) return;
                const auto active = f.plan.indices(b);
                engine_.evaluate_basis(f, b, ws);
                engine_.gather(density, active, ws.block);
                for (int d = 0; d < 4; ++d)
                    multiply(CblasNoTrans, points, k, k, 1.0, ws.phi[d].data(), k, ws.block.data(), 0.0, product[d].data());
                for (usize p = 0, t = 0; p < points; ++p) {
                    const usize q     = f.plan.start[b] + p;
                    const usize owner = static_cast<usize>(f.grid.origin.atom(q));
                    ForcePoint  point{f.grid.weights[q], channel.vrho[q], channel.vtau.empty() ? 0.0 : channel.vtau[q], {}, potential.empty() ? 0.0 : potential[q]};
                    std::copy_n(channel.flux.data() + 3 * q, 3, point.g);
                    for (usize j = 0; j < k; ++j, ++t) {
                        const usize         atom = static_cast<usize>(engine_.basis().atom[static_cast<usize>(active[j])]);
                        const FunctionForce v    = function_force(
                            engine_.view(), active[j], f.grid.points.data() + 3 * q, {product[0][t], product[1][t], product[2][t], product[3][t]},
                            {ws.phi[1][t], ws.phi[2][t], ws.phi[3][t]}, point);
                        for (usize d = 0; d < 3; ++d) {
                            out.functional[3 * atom + d] += v.functional[d];
                            if (of_point != nullptr)
                                (*of_point)[3 * q + d] += v.functional[d]; // no other thread has this batch
                            else
                                out.functional[3 * owner + d] -= v.functional[d]; // the point moves with its atom
                            out.electrostatic[3 * atom + d] += v.electrostatic[d];
                        }
                    }
                }
            }

            Molecule                          molecule_;
            HostGridEngine                    engine_;
            std::shared_ptr<const Functional> functional_;
            vec<f64>                          nuclei_;
            HostField                         field_;
            std::unique_ptr<HostField>        nonlocal_;
        };

    } // namespace

    std::unique_ptr<GridForces> make_host_grid_forces(ForceSetup setup, std::shared_ptr<const Functional> functional) {
        return std::make_unique<HostGridForces>(std::move(setup), std::move(functional));
    }

} // namespace sto_dft

#pragma once

/*
 * What the host's matrix and force engines share: basis functions and densities on the grid, batch by
 * batch. The formulas are in grid_potential_host.cpp.
 */

#include "sto_dft/basis.hpp"
#include "sto_dft/functional.hpp"
#include "sto_dft/grid.hpp"
#include "sto_dft/spin_density.hpp"
#include "sto_dft/vv10_math.hpp"

#include <cblas.h>

#include <memory>
#include <numeric>
#include <span>

namespace sto_dft {

    inline constexpr usize kHostBatch = 512;

    /** One grid with its density and the potential on it. */
    struct HostField {
        std::shared_ptr<const Grid> owner;
        const Grid&                 grid;
        BatchPlan                   plan;
        usize                       spins; // 1: the density of all electrons
        vec<f64>                    rho, sigma, tau, exc, vrho, vsigma, vtau; // laid out as Functional::evaluate() takes them
        vec<f64>                    gradient, flux;                          // spins x points x 3, see GridChannel

        HostField(std::shared_ptr<const Grid> g, const Basis& basis, std::span<const f64> cutoff, bool with_tau, usize spin_densities) :
            owner(std::move(g)), grid(*owner), plan(plan_batches(grid, basis, cutoff, kHostBatch)), spins(spin_densities) {
            const usize n = grid.size();
            exc.assign(n, 0.0);
            for (auto* v : {&rho, &vrho}) v->assign(spins * n, 0.0);
            for (auto* v : {&sigma, &vsigma}) v->assign((spins == 1 ? 1 : 3) * n, 0.0);
            for (auto* v : {&gradient, &flux}) v->assign(3 * spins * n, 0.0);
            if (with_tau)
                for (auto* v : {&tau, &vtau}) v->assign(spins * n, 0.0);
        }

        /** The gradient (or flux) of one spin at one point. */
        [[nodiscard]] const f64* at(const vec<f64>& values, usize spin, usize point) const { return values.data() + 3 * (spin * grid.size() + point); }

        [[nodiscard]] f64 total_density(usize point) const {
            f64 sum = 0.0;
            for (usize s = 0; s < spins; ++s) sum += rho[point * spins + s];
            return sum;
        }

        void compute_sigma() {
            for (usize p = 0; p < grid.size(); ++p)
                for (usize s = 0, i = 0; s < spins; ++s)
                    for (usize t = s; t < spins; ++t, ++i) {
                        const f64 *a = at(gradient, s, p), *b = at(gradient, t, p);
                        sigma[p * (spins == 1 ? 1 : 3) + i] = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
                    }
        }

        /** The derivative with respect to the gradient of each density, from that with respect to sigma. */
        void compute_flux() {
            for (usize p = 0; p < grid.size(); ++p)
                for (usize s = 0; s < spins; ++s)
                    for (usize d = 0; d < 3; ++d) {
                        f64& out = flux[3 * (s * grid.size() + p) + d];
                        if (spins == 1)
                            out = 2.0 * vsigma[p] * at(gradient, 0, p)[d];
                        else // sigma: aa, ab, bb
                            out = 2.0 * vsigma[3 * p + 2 * s] * at(gradient, s, p)[d] + vsigma[3 * p + 1] * at(gradient, 1 - s, p)[d];
                    }
        }

        [[nodiscard]] usize bytes() const noexcept {
            usize values = 0;
            for (const auto* v : {&rho, &gradient, &sigma, &tau, &exc, &vrho, &vsigma, &vtau, &flux}) values += v->size();
            return values * sizeof(f64);
        }
    };

    /** Scratch of one thread. */
    struct HostWorkspace {
        vec<f64> phi[4]; // value, d/dx, d/dy, d/dz: points x active
        vec<f64> work, block;

        explicit HostWorkspace(usize active) : work(kHostBatch * active), block(active * active) {
            for (auto& p : phi) p.resize(kHostBatch * active);
        }
    };

    inline void multiply(CBLAS_TRANSPOSE transpose, usize rows, usize columns, usize inner, f64 factor, const f64* a,
                         usize lda, const f64* b, f64 keep, f64* c) {
        cblas_dgemm(CblasRowMajor, transpose, CblasNoTrans, static_cast<int>(rows), static_cast<int>(columns),
                    static_cast<int>(inner), factor, a, static_cast<int>(lda), b, static_cast<int>(columns), keep, c,
                    static_cast<int>(columns));
    }

    class HostGridEngine {
      public:
        explicit HostGridEngine(Basis basis) : basis_(std::move(basis)), view_(basis_.view()) { }

        HostGridEngine(const HostGridEngine&)            = delete; // the view points into the basis
        HostGridEngine& operator=(const HostGridEngine&) = delete;

        [[nodiscard]] const Basis&     basis() const noexcept { return basis_; }
        [[nodiscard]] const BasisView& view() const noexcept { return view_; }

        void evaluate_basis(const HostField& f, usize b, HostWorkspace& ws) const {
            const auto active = f.plan.indices(b);
            for (usize p = 0, t = 0; p < f.plan.points(b); ++p) {
                const f64* r = f.grid.points.data() + 3 * (f.plan.start[b] + p);
                for (usize j = 0; j < active.size(); ++j, ++t) {
                    const ValueGradient v = evaluate(view_, active[j], r[0], r[1], r[2]);
                    ws.phi[0][t]          = v.v;
                    ws.phi[1][t]          = v.x;
                    ws.phi[2][t]          = v.y;
                    ws.phi[3][t]          = v.z;
                }
            }
        }

        /** `density`: as many matrices as the field has spins, one after the other. */
        void evaluate_density(HostField& f, std::span<const f64> density, bool with_tau) const {
            const usize spins = f.spins;
#pragma omp parallel
            {
                HostWorkspace ws(f.plan.max_active);
#pragma omp for schedule(dynamic)
                for (i64 bb = 0; bb < static_cast<i64>(f.plan.batches()); ++bb) {
                    const usize b = static_cast<usize>(bb), k = f.plan.functions(b), points = f.plan.points(b);
                    const usize first = f.plan.start[b];
                    if (k == 0) continue; // the fields stay zero there
                    const auto active = f.plan.indices(b);
                    evaluate_basis(f, b, ws);
                    for (usize s = 0; s < spins; ++s) {
                        gather(of_spin(density, spins, s), active, ws.block);
                        multiply(CblasNoTrans, points, k, k, 1.0, ws.phi[0].data(), k, ws.block.data(), 0.0, ws.work.data());
                        for (usize p = 0; p < points; ++p) {
                            const f64* w     = ws.work.data() + p * k;
                            const auto along = [&](usize d) { return std::inner_product(w, w + k, ws.phi[d].data() + p * k, 0.0); };
                            f.rho[(first + p) * spins + s] = along(0);
                            for (usize d = 0; d < 3; ++d) f.gradient[3 * (s * f.grid.size() + first + p) + d] = 2.0 * along(d + 1);
                            if (with_tau) f.tau[(first + p) * spins + s] = 0.0;
                        }
                        for (int d = 1; with_tau && d < 4; ++d) {
                            multiply(CblasNoTrans, points, k, k, 1.0, ws.phi[d].data(), k, ws.block.data(), 0.0, ws.work.data());
                            for (usize p = 0; p < points; ++p) {
                                const f64* w = ws.work.data() + p * k;
                                f.tau[(first + p) * spins + s] += 0.5 * std::inner_product(w, w + k, ws.phi[d].data() + p * k, 0.0);
                            }
                        }
                    }
                }
            }
            f.compute_sigma();
        }

        /** The rows and columns `active` of an N x N matrix. */
        void gather(std::span<const f64> matrix, std::span<const i32> active, vec<f64>& out) const {
            const usize n = static_cast<usize>(basis_.size()), k = active.size();
            for (usize i = 0; i < k; ++i)
                for (usize j = 0; j < k; ++j) out[i * k + j] = matrix[static_cast<usize>(active[i]) * n + static_cast<usize>(active[j])];
        }

        /** `f` holds the density of all electrons. */
        void nonlocal_correlation(HostField& f, const Functional& functional) const {
            const f64  b = functional.vv10_b(), c = functional.vv10_c(), beta = vv10_beta(b);
            vec<usize> dense;
            for (usize p = 0; p < f.grid.size(); ++p) {
                f.exc[p] = f.vrho[p] = f.vsigma[p] = 0.0;
                if (f.rho[p] > kVv10DensityFloor) dense.push_back(p);
            }
            vec<Vv10Point> point(dense.size());
            vec<f64>       weight(dense.size());
            for (usize i = 0; i < dense.size(); ++i) {
                point[i]  = vv10_point(f.rho[dense[i]], f.sigma[dense[i]], b, c);
                weight[i] = f.grid.weights[dense[i]] * f.rho[dense[i]];
            }
#pragma omp parallel for schedule(static)
            for (i64 i = 0; i < static_cast<i64>(dense.size()); ++i) {
                const f64* r = f.grid.points.data() + 3 * dense[i];
                Vv10Sum    sum;
                for (usize j = 0; j < dense.size(); ++j) {
                    const f64* s = f.grid.points.data() + 3 * dense[j];
                    const f64  x = r[0] - s[0], y = r[1] - s[1], z = r[2] - s[2];
                    vv10_add(sum, x * x + y * y + z * z, point[i].w0, point[i].k, point[j].w0, point[j].k, weight[j]);
                }
                const Vv10Value v  = vv10_finish(sum, point[i], beta);
                f.exc[dense[i]]    = v.exc;
                f.vrho[dense[i]]   = v.vrho;
                f.vsigma[dense[i]] = v.vsigma;
            }
            f.compute_flux();
        }

      private:
        Basis     basis_;
        BasisView view_;
    };

} // namespace sto_dft

#include "sto_dft/grid.hpp"

#include "sto_dft/coulomb_grid.hpp"
#include "sto_dft/grid_math.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace sto_dft {

    namespace {

        /**
         * Bragg-Slater radii (angstrom) by atomic number, 0.35 for H as Becke uses. They only shape the
         * partition: the converged integral does not depend on them.
         */
        f64 bragg_radius(int z) {
            static constexpr f64 table[] = {
                0.00, 0.35, 1.40,                                                       // -, H, He
                1.45, 1.05, 0.85, 0.70, 0.65, 0.60, 0.50, 1.50,                         // Li-Ne
                1.80, 1.50, 1.25, 1.10, 1.00, 1.00, 1.00, 1.80,                         // Na-Ar
                2.20, 1.80, 1.60, 1.40, 1.35, 1.40, 1.40, 1.40, 1.35, 1.35, 1.35, 1.35, // K-Zn
                1.30, 1.25, 1.15, 1.15, 1.15, 1.90,                                     // Ga-Kr
                2.35, 2.00, 1.80, 1.55, 1.45, 1.45, 1.35, 1.30, 1.35, 1.40, 1.60, 1.55, // Rb-Cd
                1.55, 1.45, 1.45, 1.40, 1.40, 2.10,                                     // In-Xe
                2.60, 2.15, 1.95, 1.85, 1.85, 1.85, 1.85, 1.85, 1.85, 1.80, 1.75, 1.75, // Cs-Dy
                1.75, 1.75, 1.75, 1.75, 1.75, 1.55, 1.45, 1.35, 1.35, 1.30, 1.35, 1.35, // Ho-Pt
                1.35, 1.50, 1.90, 1.80, 1.60,                                           // Au-Bi
            };
            return z > 0 && z < static_cast<int>(std::size(table)) ? table[z] : 1.5;
        }

        /** Spreads the low 21 bits of v three apart (Morton interleave). */
        u64 spread3(u64 v) {
            v &= 0x1fffffULL;
            v = (v | v << 32) & 0x1f00000000ffffULL;
            v = (v | v << 16) & 0x1f0000ff0000ffULL;
            v = (v | v << 8) & 0x100f00f00f00f00fULL;
            v = (v | v << 4) & 0x10c30c30c30c30c3ULL;
            v = (v | v << 2) & 0x1249249249249249ULL;
            return v;
        }

        constexpr f64 kBohr = 0.529177210903; // angstrom

        /**
         * Close to a nucleus the density is nearly spherical and a small angular rule is enough. A shell
         * with r < kPruning[i].radius Bragg radii (and not in an earlier region) uses the smallest rule of
         * at least kPruning[i].degree times the full rule's degree. Checked against unpruned grids on
         * water, formamide and CaCl2: energies change by less than the unpruned grid's own error.
         */
        struct PrunedRegion {
            f64 radius, degree;
        };
        constexpr PrunedRegion kPruning[] = {{0.25, 0.3}, {0.5, 0.5}, {1.0, 0.75}};

        /** Index into shell_rules() for a shell at `x` Bragg radii. */
        usize shell_region(f64 x) {
            usize region = 0;
            while (region < std::size(kPruning) && x >= kPruning[region].radius) ++region;
            return region;
        }

        /** One rule per pruned region, then the full one. */
        vec<AngularRule> shell_rules(const GridShape& shape) {
            const AngularRule full = lebedev_rule(shape.angular);
            vec<AngularRule>  rules;
            for (const PrunedRegion& region : kPruning)
                rules.push_back(shape.pruned ? lebedev_rule(lebedev_points(static_cast<int>(std::ceil(region.degree * full.degree))))
                                             : full);
            rules.push_back(full);
            return rules;
        }

    } // namespace

    GridShape grid_preset(std::string_view name) {
        if (name == "coarse") return {.radial = 50, .angular = 434};
        if (name == "small") return {.radial = 75, .angular = 770};
        if (name == "medium") return {.radial = 100, .angular = 1202};
        if (name == "heavy") return {.radial = 250, .angular = 1202};
        if (name == "fine") return {.radial = 150, .angular = 2030};
        if (name == "ultrafine") return {.radial = 250, .angular = 3470};
        throw std::invalid_argument("unknown grid '" + std::string{name} + "' (coarse, small, medium, heavy, fine or ultrafine)");
    }

    GridShape nonlocal_shape(const GridShape& shape) {
        return {.radial = shape.radial / 2, .angular = lebedev_points(lebedev_rule(shape.angular).degree / 2),
                .radius = shape.radius, .pruned = shape.pruned};
    }

    GridShape exchange_shape(const GridShape& shape) {
        if (shape.radial <= 75) return {.radial = 50, .angular = 302, .radius = shape.radius, .pruned = shape.pruned};
        if (shape.radial <= 100) return {.radial = 75, .angular = 434, .radius = shape.radius, .pruned = shape.pruned};
        return {.radial = 100, .angular = 770, .radius = shape.radius, .pruned = shape.pruned};
    }

    void gauss_legendre(int n, vec<f64>& x, vec<f64>& w) {
        x.assign(static_cast<usize>(n), 0.0);
        w.assign(static_cast<usize>(n), 0.0);
        for (int i = 0; i < n; ++i) {
            f64 z = -std::cos(std::numbers::pi * (i + 0.75) / (n + 0.5)), slope = 1.0; // ascending
            for (int it = 0; it < 100; ++it) {
                f64 p0 = 1.0, p1 = z;
                for (int k = 2; k <= n; ++k) p0 = std::exchange(p1, ((2.0 * k - 1.0) * z * p1 - (k - 1.0) * p0) / k);
                slope        = n * (z * p1 - p0) / (z * z - 1.0);
                const f64 dz = p1 / slope;
                z -= dz;
                if (std::abs(dz) < 1e-15) break;
            }
            x[i] = z;
            w[i] = 2.0 / ((1.0 - z * z) * slope * slope);
        }
    }

    void becke_weights_host(const BeckeInput& in, std::span<f64> weights) {
        const i64 count = static_cast<i64>(weights.size());
#pragma omp parallel
        {
            vec<f64> distance(static_cast<usize>(in.atoms));
#pragma omp for schedule(static)
            for (i64 p = 0; p < count; ++p) {
                const f64* r = in.points.data() + 3 * p;
                weights[p] *= becke_weight(in.atoms, in.centers.data(), in.inverse_distance.data(), in.adjust.data(),
                                           in.owner[p], r[0], r[1], r[2], distance.data(), in.steps);
            }
        }
    }

    void sort_spatially(Grid& grid) {
        const usize n = grid.size();
        if (n < 2) return;
        f64 lo[3], span = 0.0;
        for (usize d = 0; d < 3; ++d) {
            lo[d]  = std::numeric_limits<f64>::infinity();
            f64 hi = -lo[d];
            for (usize p = 0; p < n; ++p) {
                lo[d] = std::min(lo[d], grid.points[3 * p + d]);
                hi    = std::max(hi, grid.points[3 * p + d]);
            }
            span = std::max(span, hi - lo[d]);
        }
        const f64 scale = span > 0.0 ? ((1 << 21) - 1) / span : 0.0;
        vec<std::pair<u64, usize>> key(n); // ties break on the original index: deterministic
        for (usize p = 0; p < n; ++p) {
            u64 k = 0;
            for (usize d = 0; d < 3; ++d) k |= spread3(static_cast<u64>((grid.points[3 * p + d] - lo[d]) * scale)) << d;
            key[p] = {k, p};
        }
        std::ranges::sort(key);
        Grid sorted;
        sorted.points.resize(3 * n);
        sorted.weights.resize(n);
        for (usize p = 0; p < n; ++p) {
            const usize q = key[p].second;
            std::copy_n(grid.points.data() + 3 * q, 3, sorted.points.data() + 3 * p);
            sorted.weights[p] = grid.weights[q];
        }
        if (!grid.origin.shell.empty()) {
            sorted.origin = grid.origin;
            for (usize p = 0; p < n; ++p) {
                sorted.origin.shell[p]     = grid.origin.shell[key[p].second];
                sorted.origin.direction[p] = grid.origin.direction[key[p].second];
            }
        }
        grid = std::move(sorted);
    }

    BeckeTables becke_tables(const Molecule& molecule) {
        const int       atoms   = molecule.atoms();
        const vec<f64>& centers = molecule.coordinates;
        BeckeTables     out;
        out.inverse_distance.resize(static_cast<usize>(atoms) * atoms);
        out.adjust.resize(out.inverse_distance.size());
        for (int a = 0; a < atoms; ++a)
            for (int b = 0; b < atoms; ++b) {
                if (a == b) continue;
                const f64 d = std::hypot(centers[3 * a] - centers[3 * b], centers[3 * a + 1] - centers[3 * b + 1],
                                         centers[3 * a + 2] - centers[3 * b + 2]);
                if (d < 1e-10) throw std::invalid_argument("two atoms are at the same place");
                const f64 chi = bragg_radius(molecule.elements[a]) / bragg_radius(molecule.elements[b]);
                const f64 u   = (chi - 1.0) / (chi + 1.0);
                out.inverse_distance[a * atoms + b] = 1.0 / d;
                out.adjust[a * atoms + b]           = std::clamp(u / (u * u - 1.0), -0.5, 0.5);
            }
        return out;
    }

    Grid build_grid(const Molecule& molecule, const GridShape& shape, const BeckeEvaluator& becke) {
        const int atoms = molecule.atoms();
        if (atoms < 1 || shape.radial < 1 || !(shape.radius > 0.0))
            throw std::invalid_argument("invalid grid");
        const vec<f64>&   centers = molecule.coordinates;
        const BeckeTables tables  = becke_tables(molecule);

        vec<f64> x, wx;
        gauss_legendre(shape.radial, x, wx);
        Grid        grid;
        GridShells& origin = grid.origin;
        origin.radial      = shape.radial;
        origin.scale       = shape.radius;
        origin.rules       = shell_rules(shape);
        vec<i32> owner;
        for (int a = 0; a < atoms; ++a) {
            const f64 bragg = bragg_radius(molecule.elements[a]) / kBohr;
            for (int i = 0; i < shape.radial; ++i) {
                const f64          t      = 0.5 * (x[i] + 1.0);
                const f64          r      = -shape.radius * std::log1p(-t * t * t);
                const f64          wr     = 0.5 * wx[i] * shape.radius * 3.0 * t * t / (1.0 - t * t * t) * r * r;
                const usize        region = shell_region(r / bragg);
                const AngularRule& rule   = origin.rules[region];
                for (usize k = 0; k < rule.size(); ++k) {
                    for (usize d = 0; d < 3; ++d) grid.points.push_back(centers[3 * a + d] + r * rule.points[3 * k + d]);
                    grid.weights.push_back(wr * rule.weights[k]);
                    owner.push_back(a);
                    origin.shell.push_back(static_cast<i32>(origin.shells.size()));
                    origin.direction.push_back(static_cast<i32>(k));
                }
                origin.shells.push_back({a, static_cast<i32>(region), r, wr});
            }
        }
        if (atoms > 1) becke({atoms, centers, tables.inverse_distance, tables.adjust, grid.points, owner}, grid.weights);

        // The Coulomb part cuts the density with another partition: where only that one gives a point to its atom, the point
        // carries a piece of the density although the integrals do not need it. Without these points charge is missing.
        const vec<f64> share = density_partition(molecule, grid, becke);

        usize kept = 0;
        for (usize q = 0; q < grid.size(); ++q) {
            // near its own nucleus a point is light because its shell is small, and the density of a heavy atom large
            const f64 r     = grid.origin.shells[static_cast<usize>(grid.origin.shell[q])].radius;
            const f64 heavy = std::max(std::abs(grid.weights[q]), std::abs(grid.origin.product_weight(q) * share[q]));
            if (heavy < 1e-15 * std::min(1.0, r * r * r)) continue;
            std::copy_n(grid.points.data() + 3 * q, 3, grid.points.data() + 3 * kept);
            grid.origin.shell[kept]     = grid.origin.shell[q];
            grid.origin.direction[kept] = grid.origin.direction[q];
            grid.weights[kept++]        = grid.weights[q];
        }
        grid.points.resize(3 * kept);
        grid.weights.resize(kept);
        grid.origin.shell.resize(kept);
        grid.origin.direction.resize(kept);
        sort_spatially(grid);
        return grid;
    }

    BatchPlan plan_batches(const Grid& grid, const Basis& basis, std::span<const f64> radius, usize batch) {
        const usize n = static_cast<usize>(basis.size()), points = grid.size(), batches = (points + batch - 1) / batch;
        vec<vec<i32>> active(batches);
#pragma omp parallel for schedule(dynamic)
        for (i64 b = 0; b < static_cast<i64>(batches); ++b) {
            const usize first = static_cast<usize>(b) * batch, last = std::min(first + batch, points);
            f64 lo[3], hi[3];
            for (usize d = 0; d < 3; ++d) {
                lo[d] = hi[d] = grid.points[3 * first + d];
                for (usize p = first; p < last; ++p) {
                    lo[d] = std::min(lo[d], grid.points[3 * p + d]);
                    hi[d] = std::max(hi[d], grid.points[3 * p + d]);
                }
            }
            for (usize i = 0; i < n; ++i) {
                const f64* c  = basis.centers.data() + 3 * basis.atom[i];
                f64        d2 = 0.0;
                for (usize d = 0; d < 3; ++d) {
                    const f64 gap = std::max({0.0, lo[d] - c[d], c[d] - hi[d]});
                    d2 += gap * gap;
                }
                if (d2 < radius[i] * radius[i]) active[b].push_back(static_cast<i32>(i));
            }
        }
        BatchPlan plan;
        plan.start.assign(1, 0);
        plan.active_offset.assign(1, 0);
        for (usize b = 0; b < batches; ++b) {
            plan.start.push_back(std::min((b + 1) * batch, points));
            plan.active.insert(plan.active.end(), active[b].begin(), active[b].end());
            plan.active_offset.push_back(plan.active.size());
            plan.max_active = std::max(plan.max_active, active[b].size());
        }
        return plan;
    }

} // namespace sto_dft

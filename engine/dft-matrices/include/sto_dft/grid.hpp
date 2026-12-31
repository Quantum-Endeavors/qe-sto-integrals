#pragma once

/*
 * The molecular integration grid: per atom a Mura-Knowles radial grid times Lebedev angular grids,
 * weighted with Becke's partition and his atomic size adjustment.
 */

#include "sto_core/angular.hpp"
#include "sto_dft/basis.hpp"
#include "types.hpp"

#include <functional>
#include <span>
#include <string_view>

namespace sto_dft {

    using sto_core::AngularRule;
    using sto_core::lebedev_points;
    using sto_core::lebedev_rule;

    struct GridShape {
        int  radial  = 100;
        int  angular = 1202; // points of the Lebedev rule on the shells that need the most
        f64  radius  = 5.0;  // Mura-Knowles R: r = -R ln(1 - x^3)
        bool pruned  = true; // smaller rules on the shells close to the nucleus
    };

    /**
     * coarse, small, medium, heavy, fine or ultrafine. Throws std::invalid_argument on another name.
     * heavy: the shells of ultrafine with the angular rule of medium. What r2SCAN lacks near a heavy nucleus is
     * shells: the density is nearly spherical there, but the functional changes quickly between the atom's shells.
     */
    [[nodiscard]] GridShape grid_preset(std::string_view name);

    /**
     * The grid for VV10 that goes with `shape`. The nonlocal energy is small and smooth, and its cost
     * grows with the square of the number of points: half as many per direction.
     */
    [[nodiscard]] GridShape nonlocal_shape(const GridShape& shape);

    /**
     * The grid for the forces of exact exchange (exchange_forces.hpp) that goes with `shape`. Their cost grows
     * with the points and with the square of the occupied orbitals.
     */
    [[nodiscard]] GridShape exchange_shape(const GridShape& shape);

    /** The points of one atom at one distance. */
    struct GridShell {
        i32 atom;
        i32 rule;   // index into GridShells::rules
        f64 radius; // bohr
        f64 weight; // of the radial integral, r^2 included
    };

    /** How a grid is made of spheres around atoms. */
    struct GridShells {
        int              radial = 0;    // shells per atom, by increasing radius; atoms one after the other
        f64              scale  = 0.0;  // R of the radial map
        vec<AngularRule> rules;
        vec<GridShell>   shells;
        vec<i32>         shell, direction; // per point of the grid: its shell, and its point of the shell's rule

        [[nodiscard]] int atom(usize point) const noexcept { return shells[static_cast<usize>(shell[point])].atom; }
        /** The weight without the partition between atoms. */
        [[nodiscard]] f64 product_weight(usize point) const noexcept {
            const GridShell& s = shells[static_cast<usize>(shell[point])];
            return s.weight * rules[static_cast<usize>(s.rule)].weights[static_cast<usize>(direction[point])];
        }
    };

    struct Grid {
        vec<f64>   points;  // count x 3, bohr
        vec<f64>   weights; // count
        GridShells origin;  // empty for a grid that build_grid() did not make

        [[nodiscard]] usize size() const noexcept { return weights.size(); }
    };

    /** 1/R_AB and Becke's size adjustment a_AB, atoms x atoms. */
    struct BeckeTables {
        vec<f64> inverse_distance, adjust;
    };
    [[nodiscard]] BeckeTables becke_tables(const Molecule& molecule);

    /** What a Becke-weight evaluator needs: every atom's own points. */
    struct BeckeInput {
        int                  atoms;
        std::span<const f64> centers;          // atoms x 3
        std::span<const f64> inverse_distance; // atoms x atoms
        std::span<const f64> adjust;           // atoms x atoms
        std::span<const f64> points;           // count x 3
        std::span<const i32> owner;            // count: the atom a point belongs to
        int                  steps = 3;        // of becke_step()
    };

    /** Multiplies `weights` by the Becke weight of each point. */
    using BeckeEvaluator = std::function<void(const BeckeInput&, std::span<f64> weights)>;

    void becke_weights_host(const BeckeInput& input, std::span<f64> weights);

    /**
     * Builds the grid, drops points of negligible weight and sorts the rest along a space-filling curve, so that
     * consecutive points are close together (what makes screening by batch work). A point stays when it matters in
     * either partition: the grid's own or density_partition() (coulomb_grid.hpp).
     */
    [[nodiscard]] Grid build_grid(const Molecule& molecule, const GridShape& shape,
                                  const BeckeEvaluator& becke = becke_weights_host);

    /** Sorts an existing grid the same way. */
    void sort_spatially(Grid& grid);

    void gauss_legendre(int n, vec<f64>& x, vec<f64>& w);

    /** Batches of consecutive points, each with the basis functions that reach it. */
    struct BatchPlan {
        vec<usize> start;         // batches + 1
        vec<usize> active_offset; // batches + 1
        vec<i32>   active;        // function indices, ascending per batch
        usize      max_active = 0;

        [[nodiscard]] usize batches() const noexcept { return start.size() - 1; }
        [[nodiscard]] usize points(usize b) const noexcept { return start[b + 1] - start[b]; }
        [[nodiscard]] usize functions(usize b) const noexcept { return active_offset[b + 1] - active_offset[b]; }
        [[nodiscard]] std::span<const i32> indices(usize b) const noexcept {
            return std::span{active}.subspan(active_offset[b], functions(b));
        }
    };

    /** `radius`: cutoff_radii() of the basis. */
    [[nodiscard]] BatchPlan plan_batches(const Grid& grid, const Basis& basis, std::span<const f64> radius, usize batch);

} // namespace sto_dft

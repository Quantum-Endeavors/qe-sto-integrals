#pragma once

/*
 * The Coulomb potential of a density known on the grid, without four-index integrals.
 *
 * Becke's method (J. Chem. Phys. 88, 2547 (1988); 89, 2993 (1988)): a partition of space cuts the density
 * into one piece per atom, each piece is expanded in spherical harmonics on its atom's shells, and
 * Poisson's equation is solved for every (l, m) by itself. Here the radial solution is a matrix that takes
 * the values on the shells to the potential on the shells. All atoms have the same shells, so there is one
 * matrix per l, and another interaction than 1/r12 only changes these matrices.
 */

#include "sto_dft/coulomb_math.hpp"
#include "sto_dft/grid.hpp"
#include "types.hpp"

#include <memory>
#include <span>

namespace sto_dft {

    /** full / r12 + long_range erf(omega r12) / r12. */
    struct Interaction {
        f64 full = 1.0, long_range = 0.0, omega = 0.0;
    };

    class HarmonicTable {
      public:
        explicit HarmonicTable(int degree);
        [[nodiscard]] HarmonicView view() const noexcept { return {degree_, a_.data(), b_.data()}; }
        [[nodiscard]] int          width() const noexcept { return (degree_ + 1) * (degree_ + 1); }

      private:
        int      degree_;
        vec<f64> a_, b_;
    };

    /** The radii of the shells, the same for every atom. */
    class RadialShells {
      public:
        explicit RadialShells(const GridShells& origin);
        [[nodiscard]] RadialView view() const noexcept {
            return {static_cast<int>(angle_.size()), scale_, angle_.data(), radius_.data()};
        }

      private:
        f64      scale_;
        vec<f64> angle_, radius_;
    };

    /**
     * (degree + 1) matrices, shells x shells: U_l(r_i) = sum_j M_l[i, j] f_l(r_j), the potential of
     * f_l(r) Y_lm. The integral is done piece by piece between the shells, with f interpolated.
     * For l = 0 of the full interaction f is interpolated by one polynomial through all shells instead, because the core of a
     * heavy atom is too steep between neighbouring shells.
     */
    [[nodiscard]] vec<f64> radial_potential_matrices(const RadialShells& shells, int degree, const Interaction& interaction);

    /**
     * The share of each grid point that goes to its own atom's piece of the density. Unlike in the grid's
     * weights the boundary is sharper (four steps) and midway between the atoms: with the grid's own
     * partition a little of one atom's core falls to its neighbour, whose shells cannot resolve it.
     */
    [[nodiscard]] vec<f64> density_partition(const Molecule& molecule, const Grid& grid, const BeckeEvaluator& becke);

    /** The degree to which products on a shell with this rule can be expanded. */
    [[nodiscard]] int expansion_degree(const AngularRule& rule);

    /** The potential around every atom, as atom_potential() takes it. */
    struct PotentialExpansion {
        vec<f64> u;      // atoms x (degree + 1)^2 x shells
        vec<i32> degree; // atoms x shells: what lies above contributes less than kExpansionCutoff in all
    };
    inline constexpr f64 kExpansionCutoff = 1e-11;

    /** Expands a density and solves for its potential, on the host. Has what an engine needs to do the same. */
    class PoissonSolver {
      public:
        /** `grid` must come from build_grid(), `share` from density_partition(). */
        PoissonSolver(std::shared_ptr<const Grid> grid, vec<f64> share, const Interaction& interaction = {});

        [[nodiscard]] PotentialExpansion solve(std::span<const f64> density) const;

        [[nodiscard]] const HarmonicTable& harmonics() const noexcept { return harmonics_; }
        [[nodiscard]] const RadialShells&  shells() const noexcept { return shells_; }
        [[nodiscard]] int                  atoms() const noexcept { return atoms_; }

        /** Where the points of each shell begin when none is left out: shells + 1. */
        [[nodiscard]] std::span<const usize> start() const noexcept { return start_; }
        /**
         * Per shell -1 or, for the innermost shells, which build_grid() dropped because they carry no weight,
         * the shell whose spherical part stands in for theirs: the interpolation needs them.
         */
        [[nodiscard]] std::span<const i32> stand_in() const noexcept { return stand_in_; }
        [[nodiscard]] std::span<const f64> share() const noexcept { return share_; }
        /** Points of the rule x (degree + 1)^2: takes a density on a shell to its moments. */
        [[nodiscard]] std::span<const f64> projection(i32 rule) const { return projection_[static_cast<usize>(rule)]; }
        [[nodiscard]] std::span<const f64> matrices() const noexcept { return matrices_; }

      private:
        std::shared_ptr<const Grid> grid_;
        vec<usize>                  start_;
        vec<i32>                    stand_in_;
        vec<f64>                    share_;
        int                         atoms_, degree_;
        HarmonicTable               harmonics_;
        RadialShells                shells_;
        vec<f64>                    matrices_;
        vec<vec<f64>>               projection_; // per rule: points x (degree + 1)^2, angular weight included
    };

    /** Potential of the density given at every point of a grid, at the same points. */
    class CoulombGrid {
      public:
        virtual ~CoulombGrid() = default;
        virtual void build(std::span<const f64> density, std::span<f64> potential) = 0;
    };

    [[nodiscard]] std::unique_ptr<CoulombGrid> make_host_coulomb_grid(const Molecule& molecule, std::shared_ptr<const Grid> grid,
                                                                      const Interaction& interaction = {});
    [[nodiscard]] std::unique_ptr<CoulombGrid> make_cuda_coulomb_grid(const Molecule& molecule, std::shared_ptr<const Grid> grid);

} // namespace sto_dft

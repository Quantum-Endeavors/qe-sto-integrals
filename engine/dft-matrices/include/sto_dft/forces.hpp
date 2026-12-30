#pragma once

/*
 * Forces on the atoms for a Kohn-Sham density matrix D at self-consistency (spin_density.hpp has its layout).
 *
 * With the energy-weighted density W = D F D / 2 (F the Kohn-Sham matrix; with two
 * spins, the sum of D F D over them) the orbitals' response drops out:
 *
 *   dE/dR = tr D dT - tr W dS + d(electrostatics) + d(functional) + d(nuclear repulsion),
 *
 * all derivatives at fixed D. No derivatives of four-index integrals are needed:
 *
 * - T and S: differences of their closed forms.
 * - Electrostatics: nuclear attraction and Coulomb repulsion together, on the grid, with the potential of the
 *   electrons from CoulombGrid. The nucleus' own derivative is integrated by parts, so that at every point the
 *   steep parts of the density around a nucleus cancel instead of being integrated separately.
 * - Functional: the exact derivative of the energy on the grid, which moves with the atoms. Leaving the
 *   motion out costs little for a GGA but not for r2SCAN. VV10 likewise, on its own grid.
 *
 * Here "gradient" is dE/dR and the forces are its negative.
 */

#include "sto_dft/coulomb_grid.hpp"
#include "sto_dft/functional.hpp"
#include "sto_dft/grid.hpp"
#include "sto_dft/grid_potential.hpp"

#include <functional>
#include <memory>
#include <span>

namespace sto_dft {

    /** dE/dR on the grid, atoms x 3 each. */
    struct GridGradient {
        vec<f64> electrostatic, functional; // the latter with VV10
    };

    class GridForces {
      public:
        virtual ~GridForces() = default;
        /** `semilocal`, `nonlocal`: from the GridPotential that has just built the matrix of the same density. */
        [[nodiscard]] virtual GridGradient build(std::span<const f64> density, const GridFields& semilocal,
                                                 const GridFields* nonlocal) = 0;
        /**
         * d/dR of tr(P V) + tr(Q W), atoms x 3, for two fixed symmetric matrices and W_ij = <grad phi_i|V|grad phi_j>, V the
         * nuclei's attraction: what scalar relativity adds (x2c.hpp), with P the difference to the density matrix.
         */
        [[nodiscard]] virtual vec<f64> nuclear_operators(std::span<const f64> p, std::span<const f64> q) = 0;
    };

    struct ForceSetup {
        Molecule                    molecule;
        Basis                       basis;
        std::shared_ptr<const Grid> grid;               // from build_grid()
        vec<f64>                    cutoff;             // cutoff_radii() of the basis
        std::shared_ptr<const Grid> nonlocal = nullptr; // the VV10 grid, only for functionals with VV10
    };

    /** Without exact exchange, whose part is in exchange_forces.hpp. */
    [[nodiscard]] std::unique_ptr<GridForces> make_host_grid_forces(ForceSetup setup, std::shared_ptr<const Functional> functional);
    [[nodiscard]] std::unique_ptr<GridForces> make_cuda_grid_forces(ForceSetup setup, std::shared_ptr<const Functional> functional);

    /** Upper bound of the device memory make_cuda_grid_forces() and its build() take; `points` of the larger grid. */
    [[nodiscard]] usize cuda_force_bytes(usize atoms, usize functions, usize points);

    /**
     * What the engines add on the host once the density is known at every point: the terms that need no basis
     * functions, i.e. the derivatives of the nuclei's potentials and of the points' weights.
     */
    void add_nuclear_field_gradient(const Molecule& molecule, const Grid& grid, std::span<const f64> density_gradient,
                                    std::span<f64> gradient);
    void add_weight_gradient_host(const Molecule& molecule, const Grid& grid, std::span<const f64> energy_density,
                                  std::span<f64> gradient);

    /**
     * The nuclear operators are functionals on the grid like any other: tr(P V) has the derivative v with respect to the
     * density of P, tr(Q W) 2v with respect to tau of Q. `add` runs an engine's sum over the functions for one of the two:
     * it adds the motion of the functions to `gradient` and, for every point, the sum over them to the last argument
     * (points x 3). That sum is -w v times the gradient of the density or its counterpart sum_ij Q_ij grad(grad phi_i .
     * grad phi_j), with which the nuclei's own motion is the same integral as in the nonrelativistic electrostatics.
     */
    using FunctionSum = std::function<void(const GridChannel&, std::span<const f64> density, std::span<f64> gradient, vec<f64>& of_point)>;
    [[nodiscard]] vec<f64> nuclear_operator_gradient(const Molecule& molecule, const Grid& grid, std::span<const f64> nuclei,
                                                     std::span<const f64> p, std::span<const f64> q, const FunctionSum& add);

    /** Potential of the nuclei at every grid point. */
    [[nodiscard]] vec<f64> nuclear_potential(const Molecule& molecule, const Grid& grid);

    /** tr D dT - tr W dS over Slater functions, atoms x 3. */
    [[nodiscard]] vec<f64> overlap_kinetic_gradient(const Molecule& molecule, const Basis& basis, std::span<const f64> density,
                                                    std::span<const f64> energy_weighted);

    struct NuclearRepulsion {
        f64      energy = 0.0;
        vec<f64> gradient; // atoms x 3
    };
    [[nodiscard]] NuclearRepulsion nuclear_repulsion(const Molecule& molecule);

    /** D F D / 2, or the sum of D F D over two spins; N x N. */
    [[nodiscard]] vec<f64> energy_weighted_density(std::span<const f64> density, std::span<const f64> fock, usize spins = 1);

} // namespace sto_dft

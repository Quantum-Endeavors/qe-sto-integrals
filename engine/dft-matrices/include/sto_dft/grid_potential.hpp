#pragma once

/* Integration of the functional over the grid: density, energy and potential matrix. */

#include "sto_dft/basis.hpp"
#include "sto_dft/coulomb_grid.hpp"
#include "sto_dft/functional.hpp"
#include "sto_dft/grid.hpp"
#include "types.hpp"

#include <memory>
#include <span>

namespace sto_dft {

    struct GridEnergies {
        f64 semilocal = 0.0; // hartree
        f64 nonlocal  = 0.0; // VV10, hartree
        f64 electrons = 0.0; // int rho on the grid
        f64 coulomb   = 0.0; // only when the grid computes the Coulomb part
    };

    /**
     * The derivatives of the functional with respect to one density: of all electrons of a closed-shell molecule,
     * or of the electrons of one spin.
     */
    struct GridChannel {
        vec<f64> vrho;
        vec<f64> flux; // points x 3: with respect to the gradient of the density, 2 vsigma grad rho for a closed shell
        vec<f64> vtau; // empty unless the functional depends on tau
    };

    /** The density and the potentials at every point of a grid. */
    struct GridFields {
        vec<f64>         rho, gradient, exc; // of all electrons; points x 3 for the gradient
        vec<GridChannel> channels;           // one, or alpha and beta; always one for VV10, which knows only the total density
        vec<f64>         coulomb;            // potential of the density; empty unless the grid computes the Coulomb part
    };

    class GridPotential {
      public:
        virtual ~GridPotential() = default;
        /**
         * Potential matrix of the density D, N x N, without exact exchange. It includes the Coulomb matrix
         * when the setup has a CoulombGrid. With a functional of two spins, D is the density matrix of the
         * alpha electrons followed by that of the beta electrons, and so are the potentials; with one, D = 2 C C^T.
         */
        virtual GridEnergies build(std::span<const f64> density, std::span<f64> potential) = 0;
        /** What the last build() had on the semilocal or on the nonlocal grid, for the forces. */
        [[nodiscard]] virtual GridFields fields(bool nonlocal) const = 0;
        /** Grid overlap and kinetic-energy matrices: a check of the grid against the exact ones. */
        virtual void one_electron(std::span<f64> overlap, std::span<f64> kinetic) = 0;
        [[nodiscard]] virtual usize functions() const noexcept = 0;
        /** Memory it occupies on the device (on the host engine: in RAM), without scratch of a build. */
        [[nodiscard]] virtual usize device_bytes() const noexcept = 0;
    };

    /** `nonlocal`: the VV10 grid, used (and needed) only by functionals with VV10. */
    struct GridSetup {
        Basis                        basis;
        std::shared_ptr<const Grid>  semilocal;
        std::shared_ptr<const Grid>  nonlocal;
        vec<f64>                     cutoff;            // cutoff_radii() of the basis
        std::unique_ptr<CoulombGrid> coulomb = nullptr; // on the semilocal grid; null when J comes from integrals
    };

    /** Upper bound of the CUDA engine's device_bytes() for grids of these sizes and `functions` basis functions. */
    [[nodiscard]] usize cuda_grid_bytes(usize functions, usize semilocal_points, usize nonlocal_points, usize spins);

    [[nodiscard]] std::unique_ptr<GridPotential> make_host_grid_potential(GridSetup setup, std::shared_ptr<const Functional> functional);
    [[nodiscard]] std::unique_ptr<GridPotential> make_cuda_grid_potential(GridSetup setup, std::shared_ptr<const Functional> functional);

    /** Becke weights on the GPU, for build_grid(). */
    void becke_weights_cuda(const BeckeInput& input, std::span<f64> weights);

} // namespace sto_dft

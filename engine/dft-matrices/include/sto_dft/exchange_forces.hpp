#pragma once

/*
 * The part of the forces that comes from exact exchange, on a grid and without derivatives of four-index
 * integrals. With D = 2 C C^T,
 *
 *   E = -sum_ij (ij|ij),   dE/dR_A = 4 sum_(mu on A) int grad phi_mu sum_i C_mu_i Q_i,   Q_i = sum_j V_ij psi_j,
 *
 * where V_ij is the potential of psi_i psi_j, computed like the Coulomb potential in coulomb_grid.hpp. The
 * fractions of full-range and long-range exchange belong to the interaction, so a range-separated functional
 * costs the same as a global hybrid.
 *
 * The energy comes out too. Compared with the one from four-index integrals it shows the error of the grid.
 */

#include "sto_dft/forces.hpp"

#include <memory>
#include <span>

namespace sto_dft {

    /** D / 2 = C C^T: any set of orbitals that gives the density will do. */
    struct Orbitals {
        usize    count = 0;
        vec<f64> coefficients; // functions x count
    };
    inline constexpr f64 kOrbitalCutoff = 1e-13; // of a pivot, relative to the largest

    /**
     * From a pivoted Cholesky decomposition. The orbitals are localized, and as many as the density has
     * occupied ones. Throws std::invalid_argument if D is not positive.
     */
    [[nodiscard]] Orbitals occupied_orbitals(std::span<const f64> density);

    struct ExchangeGradient {
        f64      energy = 0.0;
        vec<f64> gradient; // atoms x 3
    };

    class ExchangeForces {
      public:
        virtual ~ExchangeForces()                                               = default;
        [[nodiscard]] virtual ExchangeGradient build(std::span<const f64> density) = 0;
    };

    /** Device memory make_cuda_exchange_forces() works well with; it adapts to what is free. */
    constexpr usize kExchangeForceBytes = usize{6} << 30;

    /** `interaction`: the functional's fractions of exact exchange, as in Functional. */
    [[nodiscard]] std::unique_ptr<ExchangeForces> make_host_exchange_forces(ForceSetup setup, const Interaction& interaction);
    [[nodiscard]] std::unique_ptr<ExchangeForces> make_cuda_exchange_forces(ForceSetup setup, const Interaction& interaction);

} // namespace sto_dft

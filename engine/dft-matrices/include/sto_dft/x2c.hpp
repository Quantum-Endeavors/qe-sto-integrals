#pragma once

/*
 * The scalar X2C Hamiltonian (docs/methods/scalar-x2c.md) as a function of S, T, V and W = <grad mu|V|grad nu>, and the
 * derivatives of tr(D H_x2c) with respect to the four. With those, the forces need no response of the transformation:
 *
 *   d tr(D H_x2c) = tr(P_S dS) + tr(P_T dT) + tr(P_V dV) + tr(P_W dW)      at fixed D,
 *
 * so the four take the place of density matrices. Without relativity P_V = P_T = D and P_S = P_W = 0.
 */

#include "types.hpp"

#include <optional>
#include <span>

namespace sto_dft {

    /** N x N each. */
    struct X2cMatrices {
        vec<f64> overlap, kinetic, attraction, w;
        f64      speed_of_light = 137.03599967994;
    };

    /** The matrix `qe-sto-integrals run --x2c` stores. Throws std::invalid_argument when the basis is linearly dependent. */
    [[nodiscard]] vec<f64> x2c_hamiltonian(const X2cMatrices& m);

    /** What takes the place of T + V. */
    struct CoreHamiltonian {
        vec<f64>                   matrix;     // T + V, or H_x2c
        std::optional<X2cMatrices> relativity; // what H_x2c was made from; empty for T + V
    };

    struct X2cDensities {
        vec<f64> overlap, kinetic, attraction, w; // P_S, P_T, P_V, P_W: symmetric
    };

    /** `density`: of all electrons, whatever their spin. */
    [[nodiscard]] X2cDensities x2c_densities(const X2cMatrices& m, std::span<const f64> density);

} // namespace sto_dft

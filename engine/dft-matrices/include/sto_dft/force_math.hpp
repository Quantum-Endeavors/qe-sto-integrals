#pragma once

/*
 * Derivatives of the grid energies with respect to the atoms' positions, for one basis function at one grid
 * point, host and device. The density matrix D is held fixed.
 *
 * With X_i = sum_j D_ij phi_j and X^a_i = sum_j D_ij d_a phi_j, moving the center of function i changes the
 * density by -2 X_i grad phi_i and, for the functional's other variables, its gradient and tau accordingly.
 */

#include "sto_dft/basis_math.hpp"

namespace sto_dft {

    /** What the grid point contributes: its weight, the derivatives of the functional, the electrostatic potential. */
    struct ForcePoint {
        f64 weight, vrho, vtau;
        f64 g[3];          // GridChannel::flux
        f64 electrostatic; // of electrons and nuclei
    };

    /** dE/d(center of one function). */
    struct FunctionForce {
        f64 functional[3], electrostatic[3];
    };

    /** `x`: X_i, then X^a_i; `gradient`: of phi_i at the point r. */
    STO_DFT_HD FunctionForce function_force(const BasisView& basis, int i, const f64* r, const f64 (&x)[4],
                                            const f64 (&gradient)[3], const ForcePoint& p) {
        const f64 along = 2.0 * (p.vrho * x[0] + p.g[0] * x[1] + p.g[1] * x[2] + p.g[2] * x[3]);
        f64       direction[3];
        for (int d = 0; d < 3; ++d) direction[d] = 2.0 * p.g[d] * x[0] + p.vtau * x[d + 1];
        const ValueGradient second = hessian_times(basis, i, r[0], r[1], r[2], direction[0], direction[1], direction[2]);
        const f64           s[3]   = {second.x, second.y, second.z};
        FunctionForce       out;
        for (int d = 0; d < 3; ++d) {
            out.functional[d]    = -p.weight * (along * gradient[d] + s[d]);
            out.electrostatic[d] = -2.0 * p.weight * p.electrostatic * x[0] * gradient[d];
        }
        return out;
    }

} // namespace sto_dft

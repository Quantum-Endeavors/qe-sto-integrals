#pragma once

#include <vector>

#include "sto_core/config.hpp"
#include "sto_core/plan.hpp"

namespace sto_core {

struct CoreMatrices {
    int n = 0;
    std::vector<double> S;        // (n, n), flattened
    std::vector<double> T;        // (n, n)
    std::vector<double> V_ne;     // (n, n)
    std::vector<double> H_core;   // (n, n) = T + V_ne
    // Electric dipole integrals <mu| x_k |nu>, k = x, y, z, origin at (0, 0, 0), bohr.
    // The electronic dipole is -sum_{mu nu} D_{nu mu} dipole_k[mu nu] (closed shell D).
    std::vector<double> dipole_x;  // (n, n)
    std::vector<double> dipole_y;  // (n, n)
    std::vector<double> dipole_z;  // (n, n)
    // W = <grad mu| V_ne |grad nu>, for the scalar X2C Hamiltonian; empty unless options.x2c.
    std::vector<double> W; // (n, n)
    double r_max = 0.0;
};

} // namespace sto_core

#pragma once

/* A starting density for a self-consistent calculation: superposed free atoms. */

#include "sto_dft/basis.hpp"
#include "types.hpp"

#include <optional>
#include <span>

namespace sto_dft {

    /**
     * Every atom gets the density of its neutral free atom in its own Slater functions (spherically
     * averaged restricted Hartree-Fock, the electrons of an open shell shared by its orbitals), placed block by block on the
     * diagonal. It needs no molecular integrals beyond the exact S and T: the atom's nuclear attraction
     * and its two-electron integrals are closed forms. With `speed_of_light` the atoms have the scalar
     * X2C Hamiltonian; without relativity the core orbitals of a heavy atom are far off. The trace of D S is the number of electrons of
     * the neutral atoms, whatever the charge of the molecule.
     */
    [[nodiscard]] vec<f64> starting_density(const Molecule& molecule, const Basis& basis, std::span<const f64> overlap,
                                            std::span<const f64> kinetic, std::optional<f64> speed_of_light = {});

} // namespace sto_dft

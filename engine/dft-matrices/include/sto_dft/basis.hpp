#pragma once

/* The molecule and its basis functions, as the grid integration needs them. */

#include "sto_dft/basis_math.hpp"
#include "types.hpp"

#include <span>

namespace sto_dft {

    struct Molecule {
        vec<i32> elements;    // atomic numbers
        vec<f64> coordinates; // atoms x 3, bohr

        [[nodiscard]] int atoms() const noexcept { return static_cast<int>(elements.size()); }
    };

    /** Owns what a BasisView points at. */
    struct Basis {
        bool     slater = true;
        vec<f64> centers;                   // atoms x 3
        vec<i32> atom;                      // per function
        vec<i32> quantum;                   // per function x 3: (n, l, m), or Cartesian powers
        vec<f64> zeta, norm;                // Slater
        vec<i32> primitive;                 // Gaussian: offsets, functions + 1
        vec<f64> exponent, weight;          // Gaussian primitives; weights carry every normalization

        [[nodiscard]] int       size() const noexcept { return static_cast<int>(atom.size()); }
        [[nodiscard]] BasisView view() const;
    };

    /** Slater basis; `quantum` is (n, l, m) per function. Throws std::invalid_argument on a bad shell. */
    [[nodiscard]] Basis make_slater_basis(const Molecule& molecule, vec<i32> atom, vec<i32> quantum, vec<f64> zeta);

    /** Contracted Cartesian Gaussians (tests only). */
    [[nodiscard]] Basis make_gaussian_basis(const Molecule& molecule, vec<i32> atom, vec<i32> powers,
                                            vec<i32> primitive, vec<f64> exponent, vec<f64> weight);

    [[nodiscard]] SolidHarmonicTable make_solid_harmonic_table();

    /**
     * Per function, the distance from its atom beyond which its value and gradient are below `eps` in
     * every direction (an envelope bound, not a fit).
     */
    [[nodiscard]] vec<f64> cutoff_radii(const Basis& basis, f64 eps);

} // namespace sto_dft

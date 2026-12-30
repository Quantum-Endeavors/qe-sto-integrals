#pragma once

/*
 * A density comes either as the one matrix D = 2 C C^T of a closed-shell molecule, or as those of the alpha and
 * the beta electrons, D_s = C_s C_s^T, one after the other. The matrices made from it have the same layout.
 */

#include "types.hpp"

#include <algorithm>
#include <functional>
#include <span>
#include <stdexcept>

namespace sto_dft {

    /** 1 or 2 matrices. Throws std::invalid_argument for any other size. */
    [[nodiscard]] inline usize spin_count(std::span<const f64> density, usize functions) {
        const usize one = functions * functions;
        if (one == 0 || (density.size() != one && density.size() != 2 * one))
            throw std::invalid_argument("the density matrix has the wrong size");
        return density.size() / one;
    }

    /** The part of one spin. */
    template<typename T>
    [[nodiscard]] std::span<T> of_spin(std::span<T> matrices, usize spins, usize spin) {
        const usize one = matrices.size() / spins;
        return matrices.subspan(spin * one, one);
    }

    [[nodiscard]] inline vec<f64> total_density(std::span<const f64> density, usize spins) {
        const auto first = of_spin(density, spins, 0);
        vec<f64>   total(first.begin(), first.end());
        if (spins == 2) std::ranges::transform(total, of_spin(density, spins, 1), total.begin(), std::plus{});
        return total;
    }

} // namespace sto_dft

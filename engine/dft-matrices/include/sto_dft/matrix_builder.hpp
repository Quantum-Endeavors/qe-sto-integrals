#pragma once

/*
 * The two-electron part of the Kohn-Sham matrix, for one density at a time:
 *
 *   closed shell:       V_eff   = J[D] - 1/2 (a_full K[D] + a_long K_long[D]) + V_xc
 *   alpha, beta (s):    V_eff,s = J[D_a + D_b] - (a_full K[D_s] + a_long K_long[D_s]) + V_xc,s
 *
 * spin_density.hpp has the layout of the densities; the matrices have the same, except that there is only one J.
 *
 * What a Kohn-Sham program needs per iteration besides the constant S and H. One object holds
 * everything that does not depend on the density (grid, integrals, functional).
 */

#include "sto_dft/grid_potential.hpp"
#include "sto_dft/packed_eri.hpp"
#include "types.hpp"

#include <memory>
#include <span>
#include <string>

namespace sto_dft {

    struct BuildSeconds {
        f64 exchange = 0.0; // J and K
        f64 grid     = 0.0; // everything on the grid
    };

    struct Potential {
        vec<f64> effective; // N x N, or 2 x N x N
        usize    spins = 1;

        f64 coulomb          = 0.0; // 1/2 tr(D J)
        f64 exchange_correlation = 0.0; // the sum of the next three
        f64 exact_exchange   = 0.0;
        f64 semilocal        = 0.0;
        f64 nonlocal         = 0.0;
        f64 grid_electrons   = 0.0;

        // the parts, on request; empty when the functional does not need them
        vec<f64> j, k, k_long, xc;
    };

    /**
     * V_eff of the density D from its engines, with as many spins as `functional` and `grid` were made for. `long_range` may be null when the functional needs none, `full`
     * when the grid computes the Coulomb part and there is no exact exchange (then there are no parts either).
     */
    [[nodiscard]] Potential build_potential(const Functional& functional, CoulombExchange* full, CoulombExchange* long_range,
                                            GridPotential& grid, std::span<const f64> density, bool with_parts = false,
                                            BuildSeconds* seconds = nullptr);

    /** Throws std::invalid_argument: only functionals without exact exchange do without the four-index integrals. */
    void require_no_exact_exchange(const Functional& functional);

    /** Device memory left free beside integrals and grids: the kernels' scratch, the driver. */
    constexpr usize kDeviceReserve = usize{1} << 30;

    enum class Backend { host, cuda };

    struct BuilderOptions {
        Backend backend   = Backend::cuda;
        f64     cutoff    = 1e-12; // basis functions are dropped where they fall below this
        usize   eri_bytes = 0;     // device memory for all integrals; 0 = what is free, less a reserve
    };

    /** What the integrals of a molecule look like to the builder. */
    struct MatrixInput {
        Molecule  molecule;
        Basis     basis;
        Grid      grid;
        Grid      nonlocal_grid; // only for VV10
        EriSource eri;           // 1/r12; empty: the Coulomb part comes from the grid
        EriSource eri_long;      // erf(omega r12)/r12, only for range-separated hybrids
    };

    class MatrixBuilder {
      public:
        MatrixBuilder(MatrixInput input, const std::string& functional, const BuilderOptions& options, int spins = 1);

        [[nodiscard]] Potential build(std::span<const f64> density, bool with_parts = false);

        /** Largest deviation of the grid's S and T from the exact matrices. */
        struct GridError {
            f64 overlap, kinetic;
        };
        [[nodiscard]] GridError grid_error(std::span<const f64> overlap, std::span<const f64> kinetic);

        [[nodiscard]] const Functional& functional() const noexcept { return *functional_; }
        [[nodiscard]] u64               resident_integrals() const noexcept;

      private:
        std::shared_ptr<const Functional> functional_;
        std::unique_ptr<GridPotential>    grid_;
        std::unique_ptr<CoulombExchange>  full_, long_;
    };

} // namespace sto_dft

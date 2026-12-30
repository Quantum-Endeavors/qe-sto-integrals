#pragma once

/*
 * Several molecules sharing one GPU, for a process that builds one matrix after another.
 *
 * What a molecule needs on the device (integrals, grid) is loaded at its first matrix and stays there.
 * When another molecule needs the room, the least recently used one gives way. Nothing is ever written
 * back: integrals do not change, so a molecule that comes back is read again from its result file, which
 * the operating system still holds in main memory unless something else needed that.
 */

#include "sto_dft/exchange_forces.hpp"
#include "sto_dft/x2c.hpp"
#include "sto_dft/matrix_builder.hpp"

#include <map>
#include <memory>
#include <span>
#include <string>
#include <utility>

namespace sto_dft {

    /** Where a molecule's data comes from. */
    struct MoleculeSource {
        Molecule  molecule;
        Basis     basis;
        EriSource eri;      // 1/r12; empty when the result file has none: the Coulomb part comes from the grid
        EriSource eri_long; // erf(omega r12)/r12; empty when the result file has none
        f64       omega = 0.0;
    };

    struct StoreOptions {
        Backend backend      = Backend::cuda;
        f64     cutoff       = 1e-12;
        usize   device_bytes = 0; // at most this much for all molecules; 0 = what is free, less a reserve
    };

    struct StoredPotential {
        Potential    potential;
        BuildSeconds seconds;
        f64          load_seconds = 0.0; // bringing the molecule onto the device; about 0 when it was there
    };

    struct StoredForces {
        vec<f64>     forces;             // atoms x 3, hartree/bohr: -dE/dR
        f64          energy    = 0.0;    // the total energy, nuclear repulsion included
        f64          net_force = 0.0;    // largest component of the sum over the atoms: zero but for the grid's error
        f64          exchange_grid_error = 0.0; // the exchange energy on the forces' grid less that from the integrals
        Potential    potential;          // of the same density, without parts
        BuildSeconds seconds;            // of the potential
        f64          load_seconds = 0.0, force_seconds = 0.0;
    };

    struct MoleculeState {
        usize functions      = 0;
        usize integral_bytes = 0; // both sets
        usize device_bytes   = 0; // integrals and grid now on the device
        f64   resident       = 0; // fraction of the integrals in use that is on the device
    };

    class MatrixStore {
      public:
        explicit MatrixStore(const StoreOptions& options);
        ~MatrixStore();

        /** Loads nothing yet. Throws std::invalid_argument when the name is taken. */
        void open(const std::string& name, MoleculeSource source);
        void close(const std::string& name);

        /**
         * `functional`, `grid` and the number of spin densities (spin_density.hpp) may change from call to call; the
         * integrals stay where they are.
         */
        [[nodiscard]] StoredPotential build(const std::string& name, const std::string& functional, const std::string& grid,
                                            std::span<const f64> density, bool with_parts = false);

        /**
         * Forces for a self-consistent density; `core` replaces T + V when relativistic. The matrix is built first, so that nothing but
         * the density is needed. When there is no room beside the molecule's integrals, they are dropped: the
         * next step has other ones.
         */
        [[nodiscard]] StoredForces forces(const std::string& name, const std::string& functional, const std::string& grid,
                                          std::span<const f64> density, const CoreHamiltonian& core);

        /** Frees all device memory; every molecule stays open and is loaded again when it is needed. */
        void release();

        [[nodiscard]] std::map<std::string, MoleculeState> state() const;
        [[nodiscard]] usize                                device_bytes() const;

      private:
        struct Entry;

        [[nodiscard]] Entry& find(const std::string& name) const;
        /** What may still be allocated now, within the limit and what is free. */
        [[nodiscard]] usize available() const;
        /** Evicts other molecules, least recently used first, until `bytes` are available or none is left. */
        void make_room(usize bytes, const Entry& keep);
        /** The functional for the density of `entry`'s molecule, from functionals_ if it has been used before. */
        [[nodiscard]] std::shared_ptr<const Functional> functional_for(const Entry& entry, const std::string& name,
                                                                       std::span<const f64> density);
        void load(Entry& entry, const std::shared_ptr<const Functional>& functional, const std::string& grid);

        [[nodiscard]] ExchangeGradient exchange_gradient(Entry& entry, const GridShape& shape, const Interaction& interaction,
                                                         std::span<const f64> density);

        StoreOptions                                                               options_;
        std::map<std::string, std::unique_ptr<Entry>>                              entries_;
        std::map<std::pair<std::string, usize>, std::shared_ptr<const Functional>> functionals_; // by name and spins
        u64                                                                        clock_ = 0;
    };

} // namespace sto_dft

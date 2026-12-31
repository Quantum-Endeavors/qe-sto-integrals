#include "sto_dft/matrix_store.hpp"

#include "sto_dft/spin_density.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

#ifdef STO_DFT_HAVE_CUDA
#include "cudax/runtime.hpp"
#endif

namespace sto_dft {

    namespace {
        /** Both grids of one preset, in host memory; the nonlocal one only once a functional needed it. */
        struct GridPair {
            std::shared_ptr<const Grid> semilocal, nonlocal;
        };

        /** Electrons of one spin exchange like half of a closed shell in which every one of them has a partner. */
        ExchangeGradient exchange_of_spins(ExchangeForces& forces, std::span<const f64> density, usize spins) {
            if (spins == 1) return forces.build(density);
            ExchangeGradient out;
            for (usize s = 0; s < spins; ++s) {
                const auto one = of_spin(density, spins, s);
                vec<f64>   paired(one.begin(), one.end());
                for (f64& d : paired) d *= 2.0;
                if (std::ranges::all_of(paired, [](f64 d) { return d == 0.0; })) continue; // a hydrogen atom has no beta electrons
                const ExchangeGradient part = forces.build(paired);
                out.energy += 0.5 * part.energy;
                out.gradient.resize(part.gradient.size(), 0.0);
                for (usize i = 0; i < part.gradient.size(); ++i) out.gradient[i] += 0.5 * part.gradient[i];
            }
            return out;
        }

        usize bytes_of(const EriSource& source) { return source.functions != 0 ? source.size() * sizeof(f64) : 0; }
    } // namespace

    struct MatrixStore::Entry {
        MoleculeSource                  source;
        vec<f64>                        cutoff;
        std::map<std::string, GridPair> grids;
        u64                             last_used = 0;

        // on the device
        std::unique_ptr<CoulombExchange> full, long_range;
        std::unique_ptr<GridPotential>   grid;
        std::string                      grid_key; // what `grid` was made for

        [[nodiscard]] usize device_bytes() const {
            return (full ? full->device_bytes() : 0) + (long_range ? long_range->device_bytes() : 0)
                   + (grid ? grid->device_bytes() : 0);
        }
        void drop() {
            full.reset();
            long_range.reset();
            grid.reset();
            grid_key.clear();
        }
    };

    MatrixStore::MatrixStore(const StoreOptions& options) : options_(options) {
#ifndef STO_DFT_HAVE_CUDA
        if (options_.backend == Backend::cuda) throw std::invalid_argument("this build has no CUDA support");
#endif
    }
    MatrixStore::~MatrixStore() = default;

    void MatrixStore::open(const std::string& name, MoleculeSource source) {
        if (entries_.contains(name)) throw std::invalid_argument("'" + name + "' is already open");
        const usize n = static_cast<usize>(source.basis.size());
        if ((source.eri.functions != 0 && source.eri.functions != n) || (source.eri_long.functions != 0 && source.eri_long.functions != n))
            throw std::invalid_argument("the integrals belong to another basis");
        auto entry       = std::make_unique<Entry>();
        entry->cutoff    = cutoff_radii(source.basis, options_.cutoff);
        entry->source    = std::move(source);
        entry->last_used = ++clock_;
        entries_.emplace(name, std::move(entry));
    }

    void MatrixStore::close(const std::string& name) {
        (void)find(name);
        entries_.erase(name);
    }

    MatrixStore::Entry& MatrixStore::find(const std::string& name) const {
        const auto it = entries_.find(name);
        if (it == entries_.end()) throw std::invalid_argument("'" + name + "' is not open");
        return *it->second;
    }

    usize MatrixStore::device_bytes() const {
        usize sum = 0;
        for (const auto& [name, entry] : entries_) sum += entry->device_bytes();
        return sum;
    }

    usize MatrixStore::available() const {
        usize room = std::numeric_limits<usize>::max();
        if (options_.device_bytes != 0) {
            const usize used = device_bytes();
            room             = options_.device_bytes > used ? options_.device_bytes - used : 0;
        }
#ifdef STO_DFT_HAVE_CUDA
        if (options_.backend == Backend::cuda) {
            const usize free = cudax::device_info().free_bytes;
            room             = std::min(room, free > kDeviceReserve ? free - kDeviceReserve : 0);
        }
#endif
        return room;
    }

    void MatrixStore::make_room(usize bytes, const Entry& keep) {
        while (available() < bytes) {
            Entry* oldest = nullptr;
            for (const auto& [name, entry] : entries_)
                if (entry.get() != &keep && entry->device_bytes() != 0
                    && (oldest == nullptr || entry->last_used < oldest->last_used))
                    oldest = entry.get();
            if (oldest == nullptr) return;
            oldest->drop();
        }
    }

    std::shared_ptr<const Functional> MatrixStore::functional_for(const Entry& e, const std::string& name, std::span<const f64> density) {
        const usize spins = spin_count(density, static_cast<usize>(e.source.basis.size()));
        const auto  key   = std::pair{name, spins};
        if (const auto it = functionals_.find(key); it != functionals_.end()) return it->second;
        auto made = std::make_shared<const Functional>(name, options_.backend == Backend::cuda, static_cast<int>(spins));
        return functionals_.emplace(key, std::move(made)).first->second;
    }

    void MatrixStore::load(Entry& e, const std::shared_ptr<const Functional>& functional, const std::string& grid_name) {
        const bool         cuda            = options_.backend == Backend::cuda;
        const std::string& functional_name = functional->name();
        const bool         range_separated = functional->long_range_exchange() != 0.0;
        const bool         from_grid       = e.source.eri.functions == 0; // the Coulomb part
        if (from_grid) require_no_exact_exchange(*functional);
        if (range_separated) {
            if (e.source.eri_long.functions == 0)
                throw std::invalid_argument(functional_name + " needs the long-range integrals: run qe-sto-integrals with --long-range "
                                            + std::to_string(functional->omega()));
            if (std::abs(e.source.omega - functional->omega()) > 1e-12)
                throw std::invalid_argument("the long-range integrals are for omega = " + std::to_string(e.source.omega) + ", "
                                            + functional_name + " needs " + std::to_string(functional->omega()));
        }

        const GridShape shape = grid_preset(grid_name); // throws on an unknown name, before anything is dropped
        const auto      becke = !cuda ? BeckeEvaluator{becke_weights_host} :
#ifdef STO_DFT_HAVE_CUDA
                                 BeckeEvaluator{becke_weights_cuda};
#else
                                 BeckeEvaluator{};
#endif
        GridPair& grids = e.grids[grid_name];
        if (!grids.semilocal) grids.semilocal = std::make_shared<const Grid>(build_grid(e.source.molecule, shape, becke));
        if (functional->has_vv10() && !grids.nonlocal)
            grids.nonlocal = std::make_shared<const Grid>(build_grid(e.source.molecule, nonlocal_shape(shape), becke));

        const std::string key = functional_name + "/" + std::to_string(functional->spins()) + "/" + grid_name;
        if (e.grid_key != key) {
            e.grid.reset();
            e.grid_key.clear();
        }
        const auto grid_bytes = [&](usize semilocal, usize nonlocal) -> usize {
#ifdef STO_DFT_HAVE_CUDA
            if (cuda) return cuda_grid_bytes(static_cast<usize>(e.source.basis.size()), semilocal, nonlocal, functional->spins());
#endif
            return 10 * functional->spins() * (semilocal + nonlocal) * sizeof(f64);
        };
        const auto missing = [&] {
            usize bytes = 0;
            if (!e.grid) bytes += grid_bytes(grids.semilocal->size(), functional->has_vv10() ? grids.nonlocal->size() : 0);
            if (!from_grid && !e.full) bytes += bytes_of(e.source.eri);
            if (range_separated && !e.long_range) bytes += bytes_of(e.source.eri_long);
            return bytes;
        };
        if (missing() == 0) return;
        make_room(missing(), e);
        // its own integrals may hold what the new part needs: share the memory out again
        if ((e.full || e.long_range) && available() < missing()) {
            e.drop();
            make_room(missing(), e);
        }

        // the grid first: its memory is needed whatever happens, the integrals take what is left
        if (!e.grid) {
            GridSetup setup{e.source.basis, grids.semilocal, functional->has_vv10() ? grids.nonlocal : nullptr, e.cutoff};
#ifdef STO_DFT_HAVE_CUDA
            if (cuda && from_grid) setup.coulomb = make_cuda_coulomb_grid(e.source.molecule, grids.semilocal);
            if (cuda) e.grid = make_cuda_grid_potential(std::move(setup), functional);
#endif
            if (!cuda && from_grid) setup.coulomb = make_host_coulomb_grid(e.source.molecule, grids.semilocal);
            if (!cuda) e.grid = make_host_grid_potential(std::move(setup), functional);
            e.grid_key = key;
        }
        if (from_grid) return;
        const auto integrals = [&](const EriSource& source, [[maybe_unused]] usize bytes) -> std::unique_ptr<CoulombExchange> {
#ifdef STO_DFT_HAVE_CUDA
            if (cuda) return make_cuda_coulomb_exchange(source, bytes);
#endif
            return make_host_coulomb_exchange(source);
        };
        const usize    room     = available();
        const bool     both     = !e.full && range_separated && !e.long_range;
        const EriShare share    = both ? share_device_memory(room, e.source.eri, e.source.eri_long) : EriShare{room, room};
        if (!e.full) e.full = integrals(e.source.eri, share.first);
        if (range_separated && !e.long_range) e.long_range = integrals(e.source.eri_long, share.second);
    }

    StoredPotential MatrixStore::build(const std::string& name, const std::string& functional, const std::string& grid,
                                       std::span<const f64> density, bool with_parts) {
        Entry& e    = find(name);
        e.last_used = ++clock_;
        StoredPotential out;
        try {
            const auto f     = functional_for(e, functional, density);
            const auto start = std::chrono::steady_clock::now();
            load(e, f, grid);
            out.load_seconds = std::chrono::duration<f64>(std::chrono::steady_clock::now() - start).count();
            out.potential    = build_potential(*f, e.full.get(), e.long_range.get(), *e.grid, density,
                                               with_parts, &out.seconds);
        } catch (const std::invalid_argument&) {
            throw; // the request was wrong, the data is not
        } catch (...) {
            e.drop(); // start from the files next time
            throw;
        }
        return out;
    }

    ExchangeGradient MatrixStore::exchange_gradient(Entry& e, const GridShape& shape, const Interaction& interaction,
                                                    std::span<const f64> density) {
        const usize spins = spin_count(density, static_cast<usize>(e.source.basis.size()));
        const auto  grid  = [&](const BeckeEvaluator& becke) {
            return std::make_shared<const Grid>(build_grid(e.source.molecule, shape, becke));
        };
#ifdef STO_DFT_HAVE_CUDA
        if (options_.backend == Backend::cuda) {
            e.drop(); // it takes what memory it can get
            make_room(kExchangeForceBytes, e);
            return exchange_of_spins(*make_cuda_exchange_forces({e.source.molecule, e.source.basis, grid(becke_weights_cuda), e.cutoff}, interaction),
                                     density, spins);
        }
#endif
        return exchange_of_spins(*make_host_exchange_forces({e.source.molecule, e.source.basis, grid(becke_weights_host), e.cutoff}, interaction),
                                 density, spins);
    }

    StoredForces MatrixStore::forces(const std::string& name, const std::string& functional, const std::string& grid,
                                     std::span<const f64> density, const CoreHamiltonian& core) {
        Entry&      e     = find(name);
        const usize spins = spin_count(density, static_cast<usize>(e.source.basis.size()));
        if (core.matrix.size() * spins != density.size()) throw std::invalid_argument("the density matrix has the wrong size");
        StoredPotential built = build(name, functional, grid, density);
        StoredForces    out;
        out.potential    = std::move(built.potential);
        out.seconds      = built.seconds;
        out.load_seconds = built.load_seconds;
        try {
            const auto                              start    = std::chrono::steady_clock::now();
            const std::shared_ptr<const Functional> f        = functional_for(e, functional, density);
            const Molecule&                         molecule = e.source.molecule;
            const NuclearRepulsion                  nuclei   = nuclear_repulsion(molecule);

            const vec<f64> total = total_density(density, spins);
            vec<f64>       fock  = out.potential.effective;
            for (usize i = 0; i < fock.size(); ++i) fock[i] += core.matrix[i % core.matrix.size()];
            vec<f64> kinetic = total, weighted = energy_weighted_density(density, fock, spins), attraction, w;
            if (core.relativity) {
                // the electrostatics below take D for the attraction; `attraction` is what is missing, large only near the nuclei
                X2cDensities p = x2c_densities(*core.relativity, total);
                kinetic        = std::move(p.kinetic);
                attraction     = std::move(p.attraction);
                w              = std::move(p.w);
                for (usize i = 0; i < total.size(); ++i) {
                    weighted[i] -= p.overlap[i];
                    attraction[i] -= total[i];
                }
            }
            vec<f64>   gradient = overlap_kinetic_gradient(molecule, e.source.basis, kinetic, weighted);
            const auto on_grids = [&](GridForces& forces, const GridFields& semilocal, const GridFields& nonlocal) {
                GridGradient out = forces.build(density, semilocal, &nonlocal);
                if (core.relativity) {
                    const vec<f64> more = forces.nuclear_operators(attraction, w);
                    for (usize i = 0; i < more.size(); ++i) out.electrostatic[i] += more[i];
                }
                return out;
            };

            const GridPair&    grids = e.grids.at(grid);
            ForceSetup         setup{molecule, e.source.basis, grids.semilocal, e.cutoff, f->has_vv10() ? grids.nonlocal : nullptr};
            const GridFields   fields = e.grid->fields(false), nonlocal = f->has_vv10() ? e.grid->fields(true) : GridFields{};
            const GridGradient on_grid = [&] {
#ifdef STO_DFT_HAVE_CUDA
                if (options_.backend == Backend::cuda) {
                    const usize bytes = cuda_force_bytes(static_cast<usize>(molecule.atoms()), static_cast<usize>(setup.basis.size()), setup.grid->size());
                    make_room(bytes, e);
                    if (available() < bytes) e.drop();
                    return on_grids(*make_cuda_grid_forces(std::move(setup), f), fields, nonlocal);
                }
#endif
                return on_grids(*make_host_grid_forces(std::move(setup), f), fields, nonlocal);
            }();
            if (f->full_range_exchange() != 0.0 || f->long_range_exchange() != 0.0) {
                const Interaction      x{f->full_range_exchange(), f->long_range_exchange(), f->omega()};
                const ExchangeGradient exchange = exchange_gradient(e, exchange_shape(grid_preset(grid)), x, density);
                for (usize i = 0; i < gradient.size(); ++i) gradient[i] += exchange.gradient[i];
                out.exchange_grid_error = exchange.energy - out.potential.exact_exchange;
            }
            f64 sum[3] = {};
            for (usize i = 0; i < gradient.size(); ++i) {
                gradient[i] += on_grid.electrostatic[i] + on_grid.functional[i] + nuclei.gradient[i];
                sum[i % 3] += gradient[i];
                out.forces.push_back(-gradient[i]);
            }
            for (const f64 s : sum) out.net_force = std::max(out.net_force, std::abs(s));
            out.energy = std::inner_product(total.begin(), total.end(), core.matrix.begin(), 0.0) + out.potential.coulomb
                         + out.potential.exchange_correlation + nuclei.energy;
            out.force_seconds = std::chrono::duration<f64>(std::chrono::steady_clock::now() - start).count();
        } catch (const std::invalid_argument&) {
            throw;
        } catch (...) {
            e.drop();
            throw;
        }
        return out;
    }

    void MatrixStore::release() {
        for (const auto& [name, entry] : entries_) entry->drop();
    }

    std::map<std::string, MoleculeState> MatrixStore::state() const {
        std::map<std::string, MoleculeState> out;
        for (const auto& [name, e] : entries_) {
            const u64 resident = (e->full ? e->full->resident() : 0) + (e->long_range ? e->long_range->resident() : 0);
            const u64 in_use   = (e->source.eri.functions != 0 ? e->source.eri.size() : 0) + (e->long_range ? e->source.eri_long.size() : 0);
            out[name]          = {.functions      = static_cast<usize>(e->source.basis.size()),
                                  .integral_bytes = bytes_of(e->source.eri) + bytes_of(e->source.eri_long),
                                  .device_bytes   = e->device_bytes(),
                                  .resident       = in_use != 0 ? static_cast<f64>(resident) / static_cast<f64>(in_use) : 1.0};
        }
        return out;
    }

} // namespace sto_dft

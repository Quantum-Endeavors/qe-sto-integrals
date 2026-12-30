#include "sto_dft/matrix_builder.hpp"

#include "sto_dft/spin_density.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <numeric>
#include <stdexcept>

#ifdef STO_DFT_HAVE_CUDA
#include "cudax/runtime.hpp"
#endif

namespace sto_dft {

    MatrixBuilder::MatrixBuilder(MatrixInput input, const std::string& functional, const BuilderOptions& options, int spins) :
        functional_(std::make_shared<Functional>(functional, options.backend == Backend::cuda, spins)) {
        const usize n = static_cast<usize>(input.basis.size());
        const bool  from_grid = input.eri.functions == 0;
        if (from_grid) require_no_exact_exchange(*functional_);
        else if (input.eri.functions != n) throw std::invalid_argument("the integrals belong to another basis");
        const bool range_separated = functional_->long_range_exchange() != 0.0;
        if (range_separated && input.eri_long.functions != n)
            throw std::invalid_argument(functional + " needs the long-range integrals (omega = "
                                        + std::to_string(functional_->omega()) + " bohr^-1)");
        vec<f64>  cutoff = cutoff_radii(input.basis, options.cutoff);
        GridSetup setup{std::move(input.basis), std::make_shared<const Grid>(std::move(input.grid)),
                        std::make_shared<const Grid>(std::move(input.nonlocal_grid)), std::move(cutoff)};
        if (options.backend == Backend::host) {
            if (from_grid) setup.coulomb = make_host_coulomb_grid(input.molecule, setup.semilocal);
            grid_ = make_host_grid_potential(std::move(setup), functional_);
            if (!from_grid) full_ = make_host_coulomb_exchange(input.eri);
            if (range_separated) long_ = make_host_coulomb_exchange(input.eri_long);
            return;
        }
#ifdef STO_DFT_HAVE_CUDA
        if (from_grid) setup.coulomb = make_cuda_coulomb_grid(input.molecule, setup.semilocal);
        // the grid first: its memory is needed whatever happens, the integrals take what is left
        grid_ = make_cuda_grid_potential(std::move(setup), functional_);
        if (from_grid) return;
        usize budget = options.eri_bytes;
        if (budget == 0) {
            const usize free = cudax::device_info().free_bytes;
            budget           = free > kDeviceReserve ? free - kDeviceReserve : 0;
        }
        const EriShare share = range_separated ? share_device_memory(budget, input.eri, input.eri_long) : EriShare{budget, 0};
        full_                = make_cuda_coulomb_exchange(input.eri, share.first);
        if (range_separated) long_ = make_cuda_coulomb_exchange(input.eri_long, share.second);
#else
        throw std::invalid_argument("this build has no CUDA support");
#endif
    }

    Potential MatrixBuilder::build(std::span<const f64> density, bool with_parts) {
        return build_potential(*functional_, full_.get(), long_.get(), *grid_, density, with_parts);
    }

    void require_no_exact_exchange(const Functional& functional) {
        if (functional.full_range_exchange() != 0.0 || functional.long_range_exchange() != 0.0)
            throw std::invalid_argument(functional.name() + " needs the four-index integrals for its exact exchange");
    }

    Potential build_potential(const Functional& functional, CoulombExchange* full, CoulombExchange* long_range,
                              GridPotential& grid, std::span<const f64> density, bool with_parts, BuildSeconds* seconds) {
        const usize n = grid.functions(), nn = n * n, spins = spin_count(density, n);
        if (full == nullptr) {
            require_no_exact_exchange(functional);
            if (with_parts) throw std::invalid_argument("the separate matrices need the four-index integrals");
        }
        if (spins != functional.spins()) throw std::invalid_argument("the functional was set up for another number of spin densities");
        // a density that is not symmetric would silently give a wrong exchange matrix
        for (usize s = 0; s < spins; ++s) {
            const auto d = of_spin(density, spins, s);
            for (usize i = 0; i < n; ++i)
                for (usize j = 0; j < i; ++j)
                    if (!(std::abs(d[i * n + j] - d[j * n + i]) <= 1e-8)) throw std::invalid_argument("the density matrix is not symmetric");
        }

        const f64 a_full = functional.full_range_exchange(), a_long = functional.long_range_exchange();
        Potential out;
        out.spins = spins;
        out.j.resize(nn);
        out.xc.resize(spins * nn);
        if (a_full != 0.0) out.k.resize(spins * nn);
        if (a_long != 0.0) out.k_long.resize(spins * nn);
        const vec<f64> total = total_density(density, spins);

        const auto start = std::chrono::steady_clock::now();
        if (full != nullptr && (spins == 1 || a_full == 0.0)) full->build(total, out.j, out.k);
        else if (full != nullptr) {
            vec<f64> j(nn); // J is linear in the density, and comes with K for free
            for (usize s = 0; s < spins; ++s) {
                full->build(of_spin(density, spins, s), j, of_spin(std::span{out.k}, spins, s));
                std::ranges::transform(out.j, j, out.j.begin(), std::plus{});
            }
        }
        if (a_long != 0.0) {
            if (long_range == nullptr) throw std::invalid_argument("this functional needs the long-range integrals");
            for (usize s = 0; s < spins; ++s) long_range->build(of_spin(density, spins, s), {}, of_spin(std::span{out.k_long}, spins, s));
        }
        const auto         middle   = std::chrono::steady_clock::now();
        const GridEnergies energies = grid.build(density, out.xc);
        if (seconds != nullptr) {
            seconds->exchange = std::chrono::duration<f64>(middle - start).count();
            seconds->grid     = std::chrono::duration<f64>(std::chrono::steady_clock::now() - middle).count();
        }

        const auto trace = [](std::span<const f64> d, const vec<f64>& m) { return std::inner_product(d.begin(), d.end(), m.begin(), 0.0); };
        const f64  share = spins == 1 ? 0.5 : 1.0; // of K[D]: exchange acts between electrons of the same spin
        out.effective.resize(spins * nn);
        for (usize i = 0; i < out.effective.size(); ++i) {
            f64 v = out.j[i % nn] + out.xc[i];
            if (a_full != 0.0) v -= share * a_full * out.k[i];
            if (a_long != 0.0) v -= share * a_long * out.k_long[i];
            out.effective[i] = v;
        }
        out.coulomb = full != nullptr ? 0.5 * trace(total, out.j) : energies.coulomb;
        if (a_full != 0.0) out.exact_exchange -= 0.5 * share * a_full * trace(density, out.k);
        if (a_long != 0.0) out.exact_exchange -= 0.5 * share * a_long * trace(density, out.k_long);
        out.semilocal            = energies.semilocal;
        out.nonlocal             = energies.nonlocal;
        out.exchange_correlation = out.exact_exchange + out.semilocal + out.nonlocal;
        out.grid_electrons       = energies.electrons;
        if (!with_parts)
            for (auto* m : {&out.j, &out.k, &out.k_long, &out.xc}) *m = {};
        return out;
    }

    MatrixBuilder::GridError MatrixBuilder::grid_error(std::span<const f64> overlap, std::span<const f64> kinetic) {
        vec<f64> s(overlap.size()), t(kinetic.size());
        grid_->one_electron(s, t);
        GridError error{0.0, 0.0};
        for (usize i = 0; i < s.size(); ++i) {
            error.overlap = std::max(error.overlap, std::abs(s[i] - overlap[i]));
            error.kinetic = std::max(error.kinetic, std::abs(t[i] - kinetic[i]));
        }
        return error;
    }

    u64 MatrixBuilder::resident_integrals() const noexcept { return (full_ ? full_->resident() : 0) + (long_ ? long_->resident() : 0); }

} // namespace sto_dft

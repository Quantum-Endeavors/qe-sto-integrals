#pragma once

/* Packed two-electron integrals in the result file's order, and their contraction with a density. */

#include "types.hpp"

#include <functional>
#include <memory>
#include <span>

namespace sto_dft {

    /** pair_index of docs/conventions.md for a >= b. */
    [[nodiscard]] constexpr u64 pair_index(u64 a, u64 b) noexcept { return a * (a + 1) / 2 + b; }

    /**
     * The unique integrals (ij|kl) at slot_index(i, j, k, l): row p of the lower triangle of the pair
     * matrix holds q = 0..p. Read in slices, so that a tensor larger than any one memory can be used.
     */
    struct EriSource {
        usize                                           functions = 0;
        std::function<void(u64 first, std::span<f64>)> read;

        [[nodiscard]] u64 pairs() const noexcept { return pair_index(functions, 0); }
        [[nodiscard]] u64 size() const noexcept { return pair_index(pairs(), 0); }
    };

    /** J_ij = sum_kl D_kl (ij|kl) and K_ij = sum_kl D_kl (ik|jl), for one tensor kept in memory. */
    class CoulombExchange {
      public:
        virtual ~CoulombExchange() = default;
        [[nodiscard]] virtual usize functions() const noexcept = 0;
        /** D symmetric, N x N. Either output may be empty (not computed), not both. */
        virtual void build(std::span<const f64> density, std::span<f64> coulomb, std::span<f64> exchange) = 0;
        /** Integrals kept in device memory (all of them on the host engine's "device", RAM). */
        [[nodiscard]] virtual u64 resident() const noexcept = 0;
        /** Memory it occupies on the device (on the host engine: in RAM). */
        [[nodiscard]] virtual usize device_bytes() const noexcept = 0;
    };

    /** Device memory for two tensors that share `total` bytes. */
    struct EriShare {
        usize first, second;
    };

    /**
     * Both tensors whole if they fit; otherwise the second gives way first, but keeps enough memory to be
     * streamed at full speed.
     */
    [[nodiscard]] EriShare share_device_memory(usize total, const EriSource& first, const EriSource& second);

    [[nodiscard]] std::unique_ptr<CoulombExchange> make_host_coulomb_exchange(const EriSource& source);

    /**
     * On the GPU: as many integrals as fit into `device_bytes` stay in device memory, the rest stays in
     * page-locked host memory and is streamed through the device at every build.
     */
    [[nodiscard]] std::unique_ptr<CoulombExchange> make_cuda_coulomb_exchange(const EriSource& source, usize device_bytes);

} // namespace sto_dft

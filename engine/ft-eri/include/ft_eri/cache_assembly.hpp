#pragma once

/*
 * Assemble an in-memory format-6 cache from a plan: every small dataset of
 * the schema (geometry, basis, momentum nodes, harmonics, the global and
 * canonical layouts, block grids, frames with their real Wigner columns, the
 * directed rotation schedule) in ../eri's own CacheStorage, with the radial
 * payload detached (it is generated on the device) and the rotation records
 * left to the on-demand device source. The result is a fourier_sto::PairCache
 * that passes the reader's full structural validation and feeds
 * build_contraction_plan / CudaContraction unchanged.
 */

#include "ft_eri/layout.hpp"
#include "ft_eri/plan.hpp"
#include "ft_eri/tail_rule.hpp"
#include "fourier_sto/filon.hpp"
#include "fourier_sto/pair_cache.hpp"

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ft_eri {

    inline constexpr const char* kPackageVersion = "ft-eri 0.1.0";

    /** frames/rotation_columns for n_frames unit directions (wigner.hpp layout). */
    using FrameColumnsProvider =
        std::function<std::vector<double>(const double* directions, size_t n_frames, int lmax, int m_max)>;

    struct AssemblyOptions {
        /** Host threads for the frame Wigner columns; 0 = the CPUs this process may use. */
        size_t threads = 0;
        /** Evaluates the frame columns instead of the host thread pool (ft_eri passes the device evaluation). */
        FrameColumnsProvider frame_columns;
        /**
         * Infinite-tail extension (tail_rule.hpp): the momentum axis becomes the
         * N Filon nodes followed by the rule's M tail nodes, the payload rows
         * N.. hold 1/v_i^2-scaled samples, and metadata.tail records the rule.
         * Null = the finite band only (bitwise the previous cache).
         */
        const TailRule* tail = nullptr;
    };

    struct AssemblyTimings {
        double layout_ms   = 0.0; // global + canonical layouts, block grids, rotation schedule
        double frames_ms   = 0.0; // frame rotation columns
        double validate_ms = 0.0; // PairCache construction (the reader's structural validation)
    };

    struct AssembledCache {
        GlobalLayout               global;
        CanonicalLayout            canonical;
        RotationSchedule           rotations;
        std::vector<BlockGeometry> blocks; // per atom-pair block, in block order
        fourier_sto::FilonGrid     grid;     // the low band's N Filon nodes
        std::optional<TailRule>    tail;     // the tail rule when the momentum axis is extended
        fourier_sto::Metadata      metadata;
        AssemblyTimings            timings;

        /** Filon nodes (the first n_low rows of every component). */
        [[nodiscard]] size_t n_low() const noexcept { return grid.n_nodes; }
        [[nodiscard]] size_t n_tail() const noexcept { return tail ? static_cast<size_t>(tail->n_nodes) : 0; }

        /** The validated in-memory cache (payload detached, records on demand). */
        std::unique_ptr<fourier_sto::PairCache> cache;
    };

    [[nodiscard]] AssembledCache assemble_cache(const PlanData& plan, const AssemblyOptions& options = {});

    /** metadata/sizes of the original Python implementation (builder.canonical_sizes) for these layouts. */
    [[nodiscard]] fourier_sto::CacheSizes cache_sizes(const PlanData& plan, const GlobalLayout& global,
                                                      const CanonicalLayout& canonical, const RotationSchedule& rotations);

} // namespace ft_eri

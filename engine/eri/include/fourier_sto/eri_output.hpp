#pragma once

/*
 * Packed ERI result file (HDF5, format "fourier_sto_packed_eris" v1).
 *
 * ft_eri writes its result as one self-contained hierarchical
 * HDF5 file. Besides the packed pair-space values it carries, copied from
 * the input pair cache, everything needed to look up any ERI by orbital
 * quartet — and the original plan definition — WITHOUT the multi-gigabyte
 * pair cache:
 *
 *   /                       attrs: format_name, format_version,
 *   |                       build_complete, backend, packing (doc string),
 *   |                       definition_sha256, cache_format_version,
 *   |                       cache_package_version, n_basis_functions,
 *   |                       n_pairs, n_unique_eris, one_centre
 *   |                       ("closed_form" | "none"), n_one_centre,
 *   |                       two_centre ("prolate" | "none"), n_two_centre,
 *   |                       three_centre ("becke_potential" | "none"), n_three_centre
 *   ├── eri/values          float64 [M(M+1)/2] — chunked, Fletcher32,
 *   |                       no compression, NaN fill; absent when the values
 *   |                       went into a result file (slot_ordered_values.hpp)
 *   ├── lookup/pair_index_lut  int32 [N, N]  (mu, nu) -> canonical pair ID
 *   ├── lookup/pair_orbitals   int32 [M, 2]  pair ID -> (mu, nu), mu <= nu
 *   └── plan/               the original numerical definition
 *       ├── geometry/       center_ids, center_elements, center_coordinates
 *       ├── basis/          orbital_{indices,center_ids,n,l,m,alphas,norms}
 *       └── numerical_options   result-defining settings (typed attributes)
 *
 * Lookup convention (the same deterministic packing the cache defines):
 *
 *   p = pair_index_lut[mu, nu];  q = pair_index_lut[lambda, sigma];
 *   if (p > q) swap(p, q);
 *   (mu nu | lambda sigma) = values[p * (2*M - p + 1) / 2 + (q - p)]
 *
 * One-centre entries (all four orbitals on one centre) are, with
 * OneCentreMode::exact, not the contraction's values but the exact closed form
 * (one_centre_eri.hpp): the writer overwrites them as the tensor streams through.
 *
 * The file is written to a temporary path with build_complete = 0,
 * validated, flipped to 1, and atomically renamed — same publication
 * protocol as the caches. The reader rejects anything else.
 */

#include "fourier_sto/slot_ordered_values.hpp"
#include "types.hpp"

#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace fourier_sto {

    using std::span;

    class PairCache;

    /**
     * Write one packed ERI result file next to the conventions above. The
     * plan definition and lookup tables are copied out of `cache`; `backend`
     * records which contraction produced the values ("cpu"/"cuda"). The
     * output path must end in .h5/.hdf5.
     */
    /** What the writer does with one-centre entries: overwrite them with the closed form, or not. */
    enum class OneCentreMode { off, exact };

    /** What the one-centre overwrite did (count = 0 when off). */
    struct OneCentreStats {
        usize count              = 0;   // one-centre entries of the packed tensor
        usize applied            = 0;   // entries overwritten so far (= count after finish())
        f64   evaluate_ms        = 0.0; // closed-form evaluation
        f64   apply_ms           = 0.0; // copying + patching the affected chunks
        f64   max_abs_correction = 0.0; // max |closed form - contraction value|
    };

    /**
     * The machine-readable stdout line the ERI drivers print (parsed by the qe-sto-integrals
     * driver): "ONE_CENTRE mode=exact count=... evaluate_ms=... apply_ms=...
     * max_abs_correction=...".
     */
    [[nodiscard]] std::string one_centre_report(OneCentreMode mode, const OneCentreStats& stats);

    /** "exact" | "off" -> mode; throws otherwise (the drivers' --one-centre flag). */
    [[nodiscard]] OneCentreMode parse_one_centre_mode(std::string_view text);

    /**
     * What the writer does with two-centre entries (all four orbitals on exactly two atoms):
     * overwrite them with the exact prolate-spheroidal values (two_centre_eri.hpp), or not.
     */
    enum class TwoCentreMode { off, exact };

    /** What the two-centre overwrite did (count = 0 when off). */
    struct TwoCentreStats {
        usize count              = 0;   // two-centre entries of the packed tensor
        usize applied            = 0;   // entries overwritten so far (= count after finish())
        usize atom_pairs         = 0;   // atom pairs evaluated
        usize skipped_pairs      = 0;   // atom pairs left to the contraction (an l > 3 function)
        f64   evaluate_ms        = 0.0; // building the values (overlaps the contraction)
        f64   wait_ms            = 0.0; // how long the first write() waited for them
        f64   apply_ms           = 0.0; // copying + patching the affected chunks
        f64   max_abs_correction = 0.0; // max |exact - contraction value|
    };

    /**
     * "TWO_CENTRE mode=exact count=... atom_pairs=... skipped_pairs=... evaluate_ms=... wait_ms=...
     * apply_ms=... max_abs_correction=..." (parsed by the qe-sto-integrals driver).
     */
    [[nodiscard]] std::string two_centre_report(TwoCentreMode mode, const TwoCentreStats& stats);

    /** "exact" | "off" -> mode; throws otherwise (the drivers' --two-centre flag). */
    [[nodiscard]] TwoCentreMode parse_two_centre_mode(std::string_view text);

    /**
     * What the writer does with (AA|BC) entries (two orbitals on one atom, the other two on two
     * further atoms): overwrite them with the exact-potential grid values (three_centre_eri.hpp),
     * or not.
     */
    enum class ThreeCentreMode { off, exact };

    /** What the three-centre overwrite did (count = 0 when off). */
    struct ThreeCentreStats {
        usize count              = 0;   // (AA|BC) entries of the packed tensor
        usize applied            = 0;   // entries overwritten so far (= count after finish())
        usize triples            = 0;   // atom triples evaluated
        usize skipped_triples    = 0;   // atom triples left to the contraction (an l > 4 function)
        usize grid_points        = 0;   // grid points kept, summed over triples
        usize unselected_triples = 0;   // atom triples whose entries all keep the contraction's values
        usize shell_pairs_total  = 0;   // A shell pairs over the candidate triples
        usize shell_pairs_evaluated = 0; // ... of them evaluated (selected and not screened)
        bool  device             = false; // evaluated on the GPU
        f64   evaluate_ms        = 0.0; // building the values (overlaps the contraction)
        f64   wait_ms            = 0.0; // how long the first write() waited for them
        f64   max_abs_correction = 0.0; // max |exact - contraction value|
    };

    /**
     * "THREE_CENTRE mode=exact count=... triples=... skipped_triples=... unselected_triples=...
     * shell_pairs=evaluated/total grid_points=... evaluate_ms=... wait_ms=... max_abs_correction=...
     * device=cuda" (parsed by the qe-sto-integrals driver).
     */
    [[nodiscard]] std::string three_centre_report(ThreeCentreMode mode, const ThreeCentreStats& stats);

    /** "exact" | "off" -> mode; throws otherwise (the drivers' --three-centre flag). */
    [[nodiscard]] ThreeCentreMode parse_three_centre_mode(std::string_view text);

    void write_packed_eri_hdf5(const std::filesystem::path& path, const PairCache& cache,
                               span<const f64> packed, std::string_view backend,
                               OneCentreMode one_centre = OneCentreMode::off,
                               OneCentreStats* stats = nullptr,
                               TwoCentreMode two_centre = TwoCentreMode::off,
                               TwoCentreStats* two_centre_stats = nullptr,
                               ThreeCentreMode three_centre = ThreeCentreMode::off,
                               ThreeCentreStats* three_centre_stats = nullptr);

    /**
     * The same file written incrementally: the constructor creates it (under a temporary
     * name) with every dataset but the values, write() fills eri/values chunk by chunk (any
     * order; unwritten entries read as the NaN fill), finish() marks it build_complete and
     * renames it into place. Destroyed unfinished, it removes the temporary file. Lets a
     * chunked contraction (CudaContraction::run_chunked) never hold the whole tensor.
     *
     * With OneCentreMode::exact the constructor evaluates every one-centre entry by the
     * closed form, write() overwrites those entries (a copy of only the affected 1 Mi-value
     * chunks), and finish() fails unless each was written exactly once. Every entry must
     * then be written once.
     *
     * With TwoCentreMode::exact the constructor starts building every two-centre entry on a
     * background thread (it needs only the plan, so it overlaps the contraction); the first
     * write() waits for it, and the two patches are applied together.
     *
     * ThreeCentreMode::exact does the same for every (AA|BC) entry, on its own background
     * thread; the three patches are applied together.
     *
     * With `slot_ordered` the values go there instead of into this file, which then has no
     * eri/values.
     */
    class PackedEriWriter {
      public:
        PackedEriWriter(const std::filesystem::path& path, const PairCache& cache, std::string_view backend,
                        OneCentreMode one_centre = OneCentreMode::off,
                        TwoCentreMode two_centre = TwoCentreMode::off,
                        ThreeCentreMode three_centre = ThreeCentreMode::off,
                        std::unique_ptr<SlotOrderedValues> slot_ordered = nullptr);
        ~PackedEriWriter();
        PackedEriWriter(const PackedEriWriter&)            = delete;
        PackedEriWriter& operator=(const PackedEriWriter&) = delete;

        void write(usize offset, span<const f64> values);
        void finish();

        [[nodiscard]] const OneCentreStats& one_centre_stats() const noexcept;
        [[nodiscard]] const TwoCentreStats& two_centre_stats() const noexcept;
        [[nodiscard]] const ThreeCentreStats& three_centre_stats() const noexcept;

      private:
        void write_range(usize offset, span<const f64> values);
        void join_two_centre();

        struct State;
        std::unique_ptr<State> state_;
    };

    /** Eagerly loaded, validated content of one packed ERI result file. */
    struct PackedEriFile {
        std::string definition_sha256;
        std::string backend;
        usize       n_basis = 0;
        usize       n_pairs = 0;

        vec<f64> values;         // [n_pairs*(n_pairs+1)/2]
        vec<i32> pair_index_lut; // [n_basis * n_basis], row-major
        vec<i32> pair_orbitals;  // [n_pairs * 2]

        /** Canonical pair ID of one (mu, nu) orbital pair. */
        [[nodiscard]] usize pair_id(usize mu, usize nu) const;
        /** Packed index of pair IDs (p, q) in either order. */
        [[nodiscard]] usize packed_index(usize pair_p, usize pair_q) const;
        /** One ERI by orbital quartet, straight from this file. */
        [[nodiscard]] f64 eri(usize mu, usize nu, usize lambda, usize sigma) const;
    };

    /** Load and validate one packed ERI result file. */
    [[nodiscard]] PackedEriFile read_packed_eri_hdf5(const std::filesystem::path& path);

} // namespace fourier_sto

#pragma once

/*
 * The packed ERIs written straight into a result file, in the result's order.
 *
 * ft_eri numbers the orbital pairs its own way (grouped by centres); the result file of
 * docs/result-format.md stores (i j|k l) at slot_index(i, j, k, l) = P (P + 1) / 2 + Q, where
 * P >= Q are the pairs a (a + 1) / 2 + b, a >= b, of the orbital indices. This class creates one
 * contiguous float64 dataset of that length in an HDF5 file, maps it into memory and scatters
 * every range of the tensor to its places on host threads. The mapping is file cache, so the
 * tensor needs no second copy in memory, and nothing has to read and reorder it afterwards.
 */

#include "types.hpp"

#include <filesystem>
#include <span>
#include <string>

namespace fourier_sto {

    class SlotOrderedValues {
      public:
        /**
         * Create `dataset` (at the root) in `file`, which is created when it does not exist.
         * pair_index_lut: [n_basis * n_basis] orbital pair -> pair ID of the packed order.
         */
        SlotOrderedValues(const std::filesystem::path& file, const std::string& dataset,
                          std::span<const i32> pair_index_lut, usize n_basis);
        ~SlotOrderedValues();
        SlotOrderedValues(const SlotOrderedValues&)            = delete;
        SlotOrderedValues& operator=(const SlotOrderedValues&) = delete;

        /** Entries [offset, offset + values.size()) of the packed order (p <= q, row by row). */
        void write(usize offset, std::span<const f64> values);

        /** Single entries again, after write(): values[i] at packed_indices[i], in ascending order. */
        void overwrite(std::span<const u64> packed_indices, std::span<const f64> values);

        /** Unmap; throws unless every entry was written once and is finite. */
        void finish();

      private:
        [[nodiscard]] usize row_begin(usize p) const noexcept { return p * (2 * n_pairs_ - p + 1) / 2; }
        [[nodiscard]] usize row_of(usize packed_index) const noexcept;
        void                unmap() noexcept;

        std::string name_;
        usize       n_pairs_  = 0;
        usize       n_values_ = 0;
        vec<u32>    pair_;               // packed pair ID -> pair of the result's order
        f64*        values_     = nullptr;
        void*       mapping_    = nullptr;
        usize       map_bytes_  = 0;
        usize       written_    = 0;
        usize       non_finite_ = 0;
    };

} // namespace fourier_sto

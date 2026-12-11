#pragma once

/*
 * HDF5-backed handle to the chunked, flat /radial/values dataset (format 6).
 *
 * Component c occupies the flat range [offsets[c], offsets[c+1]) laid out
 * k-major: value(c, k, j) at offsets[c] + k * n_values[c] + j. A centre's
 * canonical components are contiguous, so one centre is one contiguous
 * range and the whole payload is one read. Opening validates the storage
 * contract: rank 1, file dtype <f8, chunked, Fletcher32 on, no other filter,
 * NaN fill value.
 *
 * H5::H5File / H5::DataSet are HDF5's own reference-counted RAII classes, so
 * the object is cheaply copyable and keeps the file open as long as any copy
 * lives. Not thread-safe: reads go through one dataset handle.
 */

#include "types.hpp"

#include <H5Cpp.h>

#include <span>
#include <string>

namespace fourier_sto {

    class RadialValues {
      public:
        RadialValues() = default;

        RadialValues(const H5::H5File& file, const std::string& path, usize rdcc_bytes);

        /**
         * A payload that is not host-readable: `size` values that live
         * elsewhere (device-resident, generated in memory). size()/size_bytes()
         * report the count; read_all/read_range throw; valid() is false.
         */
        explicit RadialValues(usize detached_size);

        /** Total number of stored values. */
        [[nodiscard]] usize size() const noexcept;
        [[nodiscard]] usize size_bytes() const noexcept;
        [[nodiscard]] usize chunk_extent() const noexcept;

        /** One H5Dread of the complete dataset. */
        void read_all(std::span<f64> destination) const;

        /** One H5Dread of values[begin, begin + destination.size()). */
        void read_range(usize begin, std::span<f64> destination) const;

        [[nodiscard]] usize read_call_count() const noexcept {
            return read_calls_;
        }
        [[nodiscard]] bool valid() const noexcept {
            return opened_;
        }

      private:
        H5::H5File    file_;
        H5::DataSet   dataset_;
        usize         size_  = 0;
        usize         chunk_ = 0;
        bool          opened_ = false;
        mutable usize read_calls_ = 0;
    };

    /**
     * Scan a flat value range for NaN/Inf; throws with the global canonical
     * component / k / value indices of the first bad value, resolved through
     * the component value offsets and per-component widths.
     */
    void require_finite_values(std::span<const f64> values, usize flat_begin,
                               std::span<const i64> component_value_offsets,
                               std::span<const i32> component_n_values);

} // namespace fourier_sto

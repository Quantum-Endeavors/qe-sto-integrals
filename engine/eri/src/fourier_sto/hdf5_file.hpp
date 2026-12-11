#pragma once

/*
 * Internal HDF5 helpers shared by the pair-cache and Legendre-coefficient
 * readers, built on HDF5's official C++ API (H5Cpp, shipped with Homebrew's
 * hdf5): H5::H5File / H5::DataSet / H5::Attribute are already RAII, so no
 * hand-rolled handle wrappers exist here — just typed read functions.
 *
 * Two conventions everything below enforces:
 *
 *  - File dtypes are validated exactly: a dataset must carry the expected
 *    fixed-width little-endian file type (IEEE_F64LE, STD_I64LE, ...), not
 *    merely something HDF5 could convert from. Complex values use the one
 *    supported representation, the compound type {two IEEE_F64LE members at
 *    offsets 0 and 8} — byte-identical to interleaved re/im (complex128 /
 *    double2) — and are read with a NATIVE_DOUBLE-based compound memory
 *    type straight into c128 storage.
 *
 *  - H5::Exception does not derive from std::exception, so every helper
 *    catches it and rethrows std::runtime_error with the dataset/attribute
 *    context; callers only ever see std::exception.
 */

#include "types.hpp"

#include <H5Cpp.h>

#include <bit>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

static_assert(sizeof(c128) == 2 * sizeof(f64));
static_assert(std::is_trivially_copyable_v<c128>);
static_assert(std::endian::native == std::endian::little,
              "the cache readers support little-endian hosts only");

namespace fourier_sto::h5 {

    /** Open one file read-only; throws std::runtime_error with the path. */
    [[nodiscard]] H5::H5File open_file(const std::filesystem::path& path);

    // ---- Attributes ------------------------------------------------------

    [[nodiscard]] bool has_attribute(const H5::H5File& file, std::string_view object_path,
                                     std::string_view name);

    /** Integer attribute of any width/signedness, widened to i64. */
    [[nodiscard]] i64 read_int_attribute(const H5::H5File& file, std::string_view object_path,
                                         std::string_view name);

    [[nodiscard]] f64 read_float_attribute(const H5::H5File& file,
                                           std::string_view object_path,
                                           std::string_view name);

    /** Fixed-length ASCII string attribute. */
    [[nodiscard]] std::string read_string_attribute(const H5::H5File& file,
                                                    std::string_view object_path,
                                                    std::string_view name);

    // ---- Datasets --------------------------------------------------------

    /** Expected exact little-endian file type for one element type. */
    template<typename T>
    [[nodiscard]] const H5::PredType& expected_file_type() noexcept {
        if constexpr (std::is_same_v<T, f64>) {
            return H5::PredType::IEEE_F64LE;
        } else if constexpr (std::is_same_v<T, i64>) {
            return H5::PredType::STD_I64LE;
        } else if constexpr (std::is_same_v<T, i32>) {
            return H5::PredType::STD_I32LE;
        } else if constexpr (std::is_same_v<T, i16>) {
            return H5::PredType::STD_I16LE;
        } else {
            static_assert(!std::is_same_v<T, T>, "no HDF5 file-type mapping");
        }
    }

    /** Native memory type used for reads of one element type. */
    template<typename T>
    [[nodiscard]] const H5::PredType& native_memory_type() noexcept {
        if constexpr (std::is_same_v<T, f64>) {
            return H5::PredType::NATIVE_DOUBLE;
        } else if constexpr (std::is_same_v<T, i64>) {
            return H5::PredType::NATIVE_INT64;
        } else if constexpr (std::is_same_v<T, i32>) {
            return H5::PredType::NATIVE_INT32;
        } else if constexpr (std::is_same_v<T, i16>) {
            return H5::PredType::NATIVE_INT16;
        } else {
            static_assert(!std::is_same_v<T, T>, "no HDF5 memory-type mapping");
        }
    }

    /** Render one file datatype as a short descr-like string for messages. */
    [[nodiscard]] std::string type_string(const H5::DataType& type);

    /**
     * True when `type` is the one supported complex file representation: a
     * 16-byte compound of two IEEE_F64LE members at offsets 0 and 8.
     */
    [[nodiscard]] bool is_complex128_file_type(const H5::DataType& type);

    /** The compound {re, im} memory type over NATIVE_DOUBLE. */
    [[nodiscard]] H5::CompType complex128_memory_type();

    [[nodiscard]] usize checked_product(std::span<const u64> extents);

    [[nodiscard]] std::string shape_string(std::span<const u64> shape);

    /**
     * Read one whole dataset of the given rank into an owned vector,
     * validating the exact file datatype and the rank. The shape is written
     * to `shape_out`.
     */
    template<typename T>
    [[nodiscard]] std::vector<T> read_dataset(const H5::H5File& file, std::string_view path,
                                              usize rank, std::vector<u64>& shape_out);

    /** Complex overload: file type must be the supported compound. */
    [[nodiscard]] std::vector<c128> read_complex_dataset(const H5::H5File& file,
                                                         std::string_view path, usize rank,
                                                         std::vector<u64>& shape_out);

    [[nodiscard]] usize nonnegative_index(i64 value, std::string_view description);

    template<typename Offset>
    void validate_offsets(std::string_view name, std::span<const Offset> offsets,
                          usize expected_final) {
        if (offsets.empty()) {
            throw std::runtime_error(std::string{name} + " must be nonempty");
        }
        if (offsets.front() != 0) {
            throw std::runtime_error(std::string{name} + " must begin with zero");
        }
        for (usize index = 1; index < offsets.size(); ++index) {
            if (offsets[index] < offsets[index - 1]) {
                throw std::runtime_error(std::string{name} + " must be nondecreasing");
            }
        }
        if (offsets.back() < 0
            || static_cast<usize>(offsets.back()) != expected_final) {
            throw std::runtime_error(std::string{name} + " has an incorrect final offset");
        }
    }

} // namespace fourier_sto::h5

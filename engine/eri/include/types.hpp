#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include <cmath>
#include <complex>
#include <utility>

using i8  = int8_t;
using i16 = int16_t;
using i32 = int32_t;
using i64 = int64_t;

using u8  = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

using f32 = float;
using f64 = double;

/** NumPy complex128: two contiguous f64 (real, imag). */
using c128 = std::complex<f64>;

using usize = size_t;

template<typename T>
using vec = std::vector<T>;

/**
 * An ordered pair of 32-bit indices (orbital indices, center IDs, compact
 * center rows, ...). Access the members as pair.first and pair.second.
 */
using IndexPair = std::pair<i32, i32>;

/** Half-open integer range [begin,end). */
struct IndexRange {
    usize begin = 0;
    usize end   = 0;

    [[nodiscard]] constexpr usize size() const noexcept {
        return end - begin;
    }
    [[nodiscard]] constexpr bool empty() const noexcept {
        return begin == end;
    }
    [[nodiscard]] constexpr bool contains(usize value) const noexcept {
        return begin <= value && value < end;
    }
};

/**
 * A Cartesian vector or point in bohr.
 */
struct Vec3 {
    f64 x = 0.0;
    f64 y = 0.0;
    f64 z = 0.0;

    [[nodiscard]] Vec3 operator-(const Vec3& other) const noexcept {
        return {
            x - other.x,
            y - other.y,
            z - other.z,
        };
    }

    [[nodiscard]] f64 squared_norm() const noexcept {
        return x * x + y * y + z * z;
    }

    [[nodiscard]] f64 norm() const noexcept {
        return std::sqrt(squared_norm());
    }
};
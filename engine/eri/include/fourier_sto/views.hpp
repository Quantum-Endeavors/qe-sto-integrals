#pragma once

#include "types.hpp"
#include <mdspan>
#include <span>

namespace fourier_sto {
    using std::span;

    /**
     * Read-only dense C-order (layout_right) view of rank Rank.
     *
     * The index type is u64 — the HDF5 extent word (hsize_t) — so views are
     * built straight from stored dataset shapes without conversion on any
     * platform.
     */
    template<typename T, usize Rank>
    using MdArray = std::mdspan<const T, std::dextents<u64, Rank>, std::layout_right>;

} // namespace fourier_sto

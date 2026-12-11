#pragma once

/*
 * On-demand supply of directed rotation records to the CUDA contraction.
 *
 * A record G^(L)(D_hat) = (-i)^L S^(L)(Q_D) C^(L), L <= lmax, is a pure
 * function of the unit displacement between two expansion centres; a cache
 * file stores one per directed centre pair (rotations/real_to_u, 16,215
 * complex values per record at lmax 22 — 936 MiB for a 62-centre alkane).
 * A generator that owns the device can instead produce the record of the
 * task at hand right before the composite stage reads it. The layout is one
 * row of rotations/real_to_u: degree-major (2L+1) x (2L+1) complex blocks at
 * rotations/l_offsets[L], element [m + L][m' + L] in row-major order.
 */

#include "types.hpp"

#include <cuda_runtime.h>

namespace fourier_sto {

    class RotationRecordSource {
      public:
        virtual ~RotationRecordSource() = default;

        /**
         * Device pointer to the record for D = X_x - X_y (centre rows x, y),
         * produced on `stream` (the caller's prep stream); the data must stay
         * valid until the next call, which may reuse the same buffer.
         */
        [[nodiscard]] virtual const double2* record(usize x_row, usize y_row, cudaStream_t stream) = 0;
    };

} // namespace fourier_sto

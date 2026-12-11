#pragma once

/*
 * Directed rotation records G^(L)(D_hat) = (-i)^L S^(L)(Q_D) C^(L) generated on
 * demand, one record per contraction task, instead of the cache's stored
 * rotations/real_to_u table (936 MiB for a 62-centre alkane): ../eri's
 * CudaContraction asks for the record of (bra centre, ket centre) through the
 * RotationRecordSource interface and reads it from the device.
 *
 * Interior directions (0.01 <= beta <= pi - 0.01) are evaluated on the device
 * by the same Jacobi-polynomial small-d formula the original Python implementation uses
 * (rotation._small_d_grid), element by element in FP64; directions within
 * 0.01 rad of the poles — where the Python keeps extended precision — are
 * evaluated on the host in long double (wigner.hpp) and uploaded. Both paths
 * write the same single device buffer; the stream ordering of the contraction
 * keeps a record alive until the task that requested it has consumed it.
 */

#include "cudax/device_buf.cuh"
#include "cudax/pinned_buf.cuh"
#include "ft_eri/plan.hpp"
#include "fourier_sto/rotation_source.hpp"

#include <cstdint>
#include <vector>

namespace ft_eri {

    /**
     * frames/rotation_columns for `n_frames` unit directions, evaluated on the
     * device with the same small-d formula as the records (near-pole frames on
     * the host in long double; `host_frames` receives their count). Layout per
     * frame: wigner.hpp's frame_rotation_columns.
     */
    [[nodiscard]] std::vector<double> device_frame_rotation_columns(const double* directions, size_t n_frames, int lmax,
                                                                    int m_max, size_t* host_frames = nullptr);

    class DeviceRotationSource final : public fourier_sto::RotationRecordSource {
      public:
        DeviceRotationSource(const PlanData& plan, int lmax);

        /** The record for D = X_x - X_y, on the device, valid on `stream` until the next call. */
        const double2* record(usize x_row, usize y_row, cudaStream_t stream) override;

        /** The record for an arbitrary unit direction (tests). */
        const double2* record_for_direction(const double* direction, cudaStream_t stream);

        [[nodiscard]] size_t n_values() const noexcept { return n_values_; }
        [[nodiscard]] size_t device_records() const noexcept { return device_count_; }
        [[nodiscard]] size_t host_records() const noexcept { return host_count_; }

      private:
        std::vector<double>       centers_;
        int                       lmax_ = 0;
        size_t                    n_values_ = 0;
        cudax::DeviceBuf<int32_t> offsets_; // [lmax + 2]
        cudax::DeviceBuf<double2> record_;  // one record
        cudax::PinnedBuf<double2> staging_; // host-evaluated records
        size_t                    device_count_ = 0;
        size_t                    host_count_   = 0;
    };

} // namespace ft_eri

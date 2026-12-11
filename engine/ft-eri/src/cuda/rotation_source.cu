#include "ft_eri/rotation_source.hpp"

#include "cudax/check.cuh"
#include "ft_eri/math.hpp"
#include "ft_eri/wigner.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <span>
#include <stdexcept>
#include <vector>

namespace ft_eri {

    namespace {

        constexpr int    kThreads                       = 256;
        constexpr double kExtendedPrecisionAngleMargin  = 0.01;
        constexpr double kPi                            = 3.141592653589793238462643383279502884;

        /** d^(ell)_{rc}(beta) for an interior positive angle: rotation._small_d_grid, one element. */
        __device__ double small_d_element(int ell, int r, int c, double cos_angle, double half_sin, double half_cos) {
            const int    a    = abs(r - c);
            const int    b    = abs(r + c);
            const int    q    = ell - (a + b) / 2;
            const double sign = (c >= r) ? 1.0 : (((c - r) % 2 == 0) ? 1.0 : -1.0);
            const double a_f  = static_cast<double>(a);
            const double b_f  = static_cast<double>(b);
            const double q_f  = static_cast<double>(q);
            double       ratio = 1.0;
            for (int j = 1; j <= a; ++j) {
                ratio = ratio * ((q_f + b_f + static_cast<double>(j)) / (q_f + static_cast<double>(j)));
            }
            double previous = 1.0;
            double current  = 0.5 * ((a_f - b_f) + (a_f + b_f + 2.0) * cos_angle);
            double value    = (q == 0) ? previous : current;
            for (int n = 2; n <= q; ++n) {
                const double nf = static_cast<double>(n);
                const double c0 = 2.0 * nf * (nf + a_f + b_f) * (2.0 * nf + a_f + b_f - 2.0);
                const double c1 = (2.0 * nf + a_f + b_f - 1.0)
                                  * ((2.0 * nf + a_f + b_f) * (2.0 * nf + a_f + b_f - 2.0) * cos_angle + (a_f * a_f - b_f * b_f));
                const double c2   = 2.0 * (nf + a_f - 1.0) * (nf + b_f - 1.0) * (2.0 * nf + a_f + b_f);
                const double next = (c1 * current - c2 * previous) / c0;
                previous          = current;
                current           = next;
                value             = current;
            }
            return sign * sqrt(ratio) * pow(half_sin, a_f) * pow(half_cos, b_f) * value;
        }

        /** d(-beta)[s][k] e^{i k alpha}: one entry of S^(ell)(Q_D). */
        __device__ double2 s_entry(int ell, int s, int k, double alpha, double cos_angle, double half_sin,
                                   double half_cos) {
            double d = small_d_element(ell, s, k, cos_angle, half_sin, half_cos);
            if ((s - k) % 2 != 0) d = -d; // d(-beta) = (-1)^(s-k) d(beta)
            double sin_phase, cos_phase;
            sincos(alpha * static_cast<double>(k), &sin_phase, &cos_phase);
            return make_double2(d * cos_phase, d * sin_phase);
        }

        /**
         * The nonzero entries C^(ell)[k][m] of real-index column m
         * (rotation.real_to_complex_matrix): complex rows k and values; returns
         * the count (1 for m = 0, else 2).
         */
        __device__ int real_to_complex_column(int m, int* rows, double2* values) {
            constexpr double inverse_sqrt2 = 0.70710678118654752440;
            if (m == 0) {
                rows[0]   = 0;
                values[0] = make_double2(1.0, 0.0);
                return 1;
            }
            const int    p     = abs(m);
            const double phase = (p % 2) ? -1.0 : 1.0;
            rows[0]            = p;
            rows[1]            = -p;
            if (m > 0) {
                values[0] = make_double2(phase * inverse_sqrt2, 0.0); // C[+p][+p]
                values[1] = make_double2(inverse_sqrt2, 0.0);         // C[-p][+p]
            } else {
                values[0] = make_double2(0.0, -phase * inverse_sqrt2); // C[+p][-p]
                values[1] = make_double2(0.0, inverse_sqrt2);          // C[-p][-p]
            }
            return 2;
        }

        __device__ double2 complex_multiply(double2 a, double2 b) {
            return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
        }

        /**
         * Rreal^(ell)[m][m'] = sum_{k, j} C[k][m] S[j][k] conj(C[j][m']) for every
         * frame's (ell, m, m') with |m'| <= m_max, in the frames/rotation_columns
         * layout (zero where |m'| > ell). Frames flagged `on_host` are skipped
         * (the host writes them). One thread per output value.
         */
        __global__ void frame_columns_kernel(const double* __restrict__ alphas, const double* __restrict__ betas,
                                             const int32_t* __restrict__ on_host, int n_frames, int lmax, int m_max,
                                             const int32_t* __restrict__ offsets, int n_values, double* __restrict__ out) {
            const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (index >= static_cast<size_t>(n_frames) * n_values) return;
            const int frame = static_cast<int>(index / n_values);
            const int value = static_cast<int>(index % n_values);
            if (on_host[frame]) return;
            int ell = 0;
            while (ell < lmax && value >= offsets[ell + 1]) ++ell;
            const int width   = 2 * m_max + 1;
            const int rel     = value - offsets[ell];
            const int m       = rel / width - ell;
            const int m_prime = rel % width - m_max;
            if (m_prime < -ell || m_prime > ell) {
                out[index] = 0.0;
                return;
            }
            const double alpha     = alphas[frame];
            const double beta      = betas[frame];
            const double cos_angle = cos(beta);
            double       half_sin, half_cos;
            sincos(0.5 * beta, &half_sin, &half_cos);

            int     left_rows[2], right_rows[2];
            double2 left_values[2], right_values[2];
            const int n_left  = real_to_complex_column(m, left_rows, left_values);
            const int n_right = real_to_complex_column(m_prime, right_rows, right_values);
            double2   sum     = make_double2(0.0, 0.0);
            for (int i = 0; i < n_left; ++i) {
                for (int j = 0; j < n_right; ++j) {
                    // C[k][m] * S[j][k] * conj(C[j][m'])
                    const double2 s    = s_entry(ell, right_rows[j], left_rows[i], alpha, cos_angle, half_sin, half_cos);
                    const double2 conj = make_double2(right_values[j].x, -right_values[j].y);
                    const double2 term = complex_multiply(complex_multiply(left_values[i], s), conj);
                    sum.x += term.x;
                    sum.y += term.y;
                }
            }
            out[index] = sum.x;
        }

        /**
         * G^(ell)[s][q] = (-i)^ell sum_k S[s][k] C[k][q] for every (ell, s, q) of
         * the record, C having one (q = 0) or two (k = +-|q|) nonzero entries per
         * real-index column (rotation.real_to_complex_matrix).
         */
        __global__ void record_kernel(double alpha, double beta, int lmax, const int32_t* __restrict__ offsets,
                                      int n_values, double2* __restrict__ out) {
            const int index = blockIdx.x * blockDim.x + threadIdx.x;
            if (index >= n_values) return;
            int ell = 0;
            while (ell < lmax && index >= offsets[ell + 1]) ++ell;
            const int dim = 2 * ell + 1;
            const int rel = index - offsets[ell];
            const int s   = rel / dim - ell;
            const int q   = rel % dim - ell;

            const double cos_angle = cos(beta);
            double       half_sin, half_cos;
            sincos(0.5 * beta, &half_sin, &half_cos);

            double2 sum = make_double2(0.0, 0.0);
            if (q == 0) {
                sum = s_entry(ell, s, 0, alpha, cos_angle, half_sin, half_cos);
            } else {
                constexpr double inverse_sqrt2 = 0.70710678118654752440;
                const int        p             = abs(q);
                const double     phase         = (p % 2) ? -1.0 : 1.0;
                const double2    s_plus        = s_entry(ell, s, p, alpha, cos_angle, half_sin, half_cos);
                const double2    s_minus       = s_entry(ell, s, -p, alpha, cos_angle, half_sin, half_cos);
                if (q > 0) {
                    // C[+p][+q] = (-1)^p / sqrt2,  C[-p][+q] = 1 / sqrt2
                    sum.x = s_plus.x * (phase * inverse_sqrt2) + s_minus.x * inverse_sqrt2;
                    sum.y = s_plus.y * (phase * inverse_sqrt2) + s_minus.y * inverse_sqrt2;
                } else {
                    // C[+p][-p] = -i (-1)^p / sqrt2,  C[-p][-p] = i / sqrt2
                    const double c_plus_imag  = -phase * inverse_sqrt2;
                    const double c_minus_imag = inverse_sqrt2;
                    sum.x = -s_plus.y * c_plus_imag - s_minus.y * c_minus_imag;
                    sum.y = s_plus.x * c_plus_imag + s_minus.x * c_minus_imag;
                }
            }
            // (-i)^ell
            double2 result;
            switch (ell % 4) {
                case 0: result = sum; break;
                case 1: result = make_double2(sum.y, -sum.x); break;  // -i z
                case 2: result = make_double2(-sum.x, -sum.y); break; // -z
                default: result = make_double2(-sum.y, sum.x); break; // i z
            }
            out[index] = result;
        }

    } // namespace

    std::vector<double> device_frame_rotation_columns(const double* directions, size_t n_frames, int lmax, int m_max,
                                                      size_t* host_frames) {
        const std::vector<int64_t> offsets  = frame_column_offsets(lmax, m_max);
        const size_t               n_values = static_cast<size_t>(offsets.back());
        std::vector<double>        columns(n_frames * n_values, 0.0);
        if (n_frames == 0) {
            if (host_frames != nullptr) *host_frames = 0;
            return columns;
        }
        std::vector<double>  alphas(n_frames), betas(n_frames);
        std::vector<int32_t> on_host(n_frames, 0);
        size_t               host_count = 0;
        for (size_t frame = 0; frame < n_frames; ++frame) {
            const auto [alpha, beta] = alignment_angles(directions + 3 * frame);
            alphas[frame]            = alpha;
            betas[frame]             = beta;
            if (!(beta >= kExtendedPrecisionAngleMargin && beta <= kPi - kExtendedPrecisionAngleMargin)) {
                on_host[frame] = 1;
                ++host_count;
            }
        }
        cudax::DeviceBuf<double>  alphas_dev(n_frames), betas_dev(n_frames);
        cudax::DeviceBuf<int32_t> on_host_dev(n_frames), offsets_dev(offsets.size());
        cudax::DeviceBuf<double>  out(n_frames * n_values);
        alphas_dev.copy_from_host(std::span<const double>{alphas});
        betas_dev.copy_from_host(std::span<const double>{betas});
        on_host_dev.copy_from_host(std::span<const int32_t>{on_host});
        std::vector<int32_t> offsets32(offsets.begin(), offsets.end());
        offsets_dev.copy_from_host(std::span<const int32_t>{offsets32});
        const size_t total = n_frames * n_values;
        frame_columns_kernel<<<static_cast<unsigned>((total + kThreads - 1) / kThreads), kThreads>>>(
            alphas_dev.data(), betas_dev.data(), on_host_dev.data(), static_cast<int>(n_frames), lmax, m_max,
            offsets_dev.data(), static_cast<int>(n_values), out.data());
        CUDAX_CHECK(cudaGetLastError());
        CUDAX_CHECK(cudaDeviceSynchronize());
        out.copy_to_host(columns);
        for (size_t frame = 0; frame < n_frames; ++frame) {
            if (on_host[frame]) {
                const std::vector<double> row = frame_rotation_columns(directions + 3 * frame, lmax, m_max);
                std::copy(row.begin(), row.end(), columns.begin() + static_cast<std::ptrdiff_t>(frame * n_values));
            }
        }
        if (host_frames != nullptr) *host_frames = host_count;
        return columns;
    }

    DeviceRotationSource::DeviceRotationSource(const PlanData& plan, int lmax) :
        centers_(plan.center_coordinates), lmax_(lmax) {
        const std::vector<int64_t> offsets = rotation_l_offsets(lmax);
        n_values_                          = static_cast<size_t>(offsets.back());
        std::vector<int32_t> offsets32(offsets.begin(), offsets.end());
        offsets_ = cudax::DeviceBuf<int32_t>(offsets32.size());
        offsets_.copy_from_host(std::span<const int32_t>{offsets32});
        record_  = cudax::DeviceBuf<double2>(n_values_);
        staging_ = cudax::PinnedBuf<double2>(n_values_);
    }

    const double2* DeviceRotationSource::record(usize x_row, usize y_row, cudaStream_t stream) {
        const double* x = centers_.data() + 3 * x_row;
        const double* y = centers_.data() + 3 * y_row;
        const double  displacement[3]{x[0] - y[0], x[1] - y[1], x[2] - y[2]};
        const double  distance = norm3(displacement); // the layout's own rounding (math.hpp)
        if (!(distance > 0.0)) {
            throw std::runtime_error("rotation record requested for a zero displacement");
        }
        const double direction[3]{displacement[0] / distance, displacement[1] / distance, displacement[2] / distance};
        return record_for_direction(direction, stream);
    }

    const double2* DeviceRotationSource::record_for_direction(const double* direction, cudaStream_t stream) {
        const auto [alpha, beta] = alignment_angles(direction);
        if (beta >= kExtendedPrecisionAngleMargin && beta <= kPi - kExtendedPrecisionAngleMargin) {
            record_kernel<<<static_cast<unsigned>((n_values_ + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
                alpha, beta, lmax_, offsets_.data(), static_cast<int>(n_values_), record_.data());
            CUDAX_CHECK(cudaGetLastError());
            ++device_count_;
            return record_.data();
        }
        // Near a pole: the host's extended-precision evaluation (exact endpoints
        // included). The previous record must be consumed before the staging
        // buffer and the device record are overwritten.
        CUDAX_CHECK(cudaStreamSynchronize(stream));
        const std::vector<Complex> row = rotation_record(direction, lmax_);
        for (size_t i = 0; i < n_values_; ++i) {
            staging_.data()[i] = make_double2(row[i].real(), row[i].imag());
        }
        CUDAX_CHECK(cudaMemcpyAsync(record_.data(), staging_.data(), n_values_ * sizeof(double2), cudaMemcpyHostToDevice,
                                    stream));
        CUDAX_CHECK(cudaStreamSynchronize(stream));
        ++host_count_;
        return record_.data();
    }

} // namespace ft_eri

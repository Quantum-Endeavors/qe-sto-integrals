#pragma once

#include "fourier_sto/views.hpp"
#include "types.hpp"

#include <H5Cpp.h>

#include <filesystem>
#include <string>
#include <vector>

namespace fourier_sto {

    /** Owned coefficient storage; every public span points into it. */
    struct CoefficientStorage {
        H5::H5File       file;
        std::vector<f64> values;
        std::vector<i64> mu_offsets;
        std::vector<i32> mu_dimensions;
    };

    /**
     * Universal normalized Legendre-product coupling coefficients.
     *
     * This archive is universal — it depends only on Lmax and the
     * associated-Legendre convention — and is deliberately separate from the
     * molecule pair cache, with its own format name and version. It is one
     * small HDF5 file (format 2):
     *
     *   /                        attrs: format_name, format_version,
     *   |                        generator_version, lmax, nmax,
     *   |                        build_complete
     *   ├── coefficients/values        float64, contiguous, uncompressed
     *   ├── coefficients/mu_offsets    int64
     *   ├── coefficients/mu_dimensions int32
     *   └── metadata                 attrs: convention markers + validation
     *
     * Stored-value convention (fused spherical-harmonic normalizations)
     * -----------------------------------------------------------------
     * The raw associated-Legendre product expansion
     *
     *   P_ell^mu(u) P_ell'^mu(u) = sum_n a^mu_{n,ell ell'} P_n(u)
     *
     * is never stored directly. Each stored value fuses both
     * spherical-harmonic normalization factors:
     *
     *   a_bar^mu_{n,ell ell'} = N_{ell mu} N_{ell' mu} a^mu_{n,ell ell'},
     *
     *   N_{ell mu} = sqrt((2 ell + 1)/(4 pi) * (ell - mu)!/(ell + mu)!).
     *
     * The stored values do NOT include the outside 4*pi, the i^n phase, or
     * the spherical Bessel factor j_n(x).
     *
     * Axial coupling assembly (the one place this formula is defined)
     * ---------------------------------------------------------------
     *
     *   T^m_{ell ell'}(kD) = 4*pi * sum_{n=0}^{ell+ell'}
     *                          a_bar^{|m|}_{n,ell ell'} * i^n * j_n(kD).
     *
     * Apply the outside 4*pi exactly once, and never multiply by
     * N_{ell mu} N_{ell' mu} again — it is already inside the stored value.
     * The 4*pi is the product of 2*pi from the azimuthal integral and the 2
     * from int_{-1}^{1} e^{i x u} P_n(u) du = 2 i^n j_n(x); do not introduce
     * an additional factor of 2.
     *
     * At x = 0 this reduces to the identity the loader always verifies:
     *
     *   4*pi * a_bar^mu_{0,ell ell'} = delta_{ell ell'}.
     *
     * Layout
     * ------
     * For each mu in [0, Lmax], with d_mu = Lmax - mu + 1, the mu-block is a
     * dense row-major [n, ell - mu, ell' - mu] array of logical shape
     * (nmax + 1, d_mu, d_mu); all blocks are concatenated inside `values` and
     * located by `mu_offsets`. A value may be nonzero only when
     *
     *   |ell - ell'| <= n <= ell + ell',
     *   ell + ell' + n is even,
     *   mu <= min(ell, ell');
     *
     * forbidden entries are stored as exact zeros.
     *
     * Loading always performs the full validation suite — format identity
     * and build_complete, exact fixed-width dtypes, offsets and block
     * dimensions, the convention markers
     * (harmonic_normalizations_are_fused = 1, four_pi_is_fused = 0),
     * finiteness, symmetry in (ell, ell'), selection-rule zeros, and the
     * T(0) = I identity above. There is no unchecked load path.
     *
     * The public state is immutable and read directly, like PairCache:
     *
     *   LegendreCoefficients coefficients{"legendre_coefficients_L22.h5"};
     *   const auto degree = coefficients.lmax;
     *   const f64  value  = coefficients.coefficient(mu, n, ell, ell_prime);
     */
    class LegendreCoefficients {
      private:
        // Must be declared before every member whose span points into it.
        const CoefficientStorage storage_;

      public:
        const std::string format_name;
        const i32         format_version;
        const i32         generator_version;

        /** Maximum retained angular degree Lmax. */
        const usize lmax;
        /** Maximum Legendre expansion degree; always 2 * lmax. */
        const usize nmax;

        /** All fused coefficients: the concatenated row-major mu-blocks. */
        const span<const f64> values;
        /** Block bounds: mu-block = values[mu_offsets[mu], mu_offsets[mu+1]). */
        const span<const i64> mu_offsets;
        /** Per-mu block dimension d_mu = lmax - mu + 1. */
        const span<const i32> mu_dimensions;

        explicit LegendreCoefficients(const std::filesystem::path& path);

        LegendreCoefficients(const LegendreCoefficients&)            = delete;
        LegendreCoefficients& operator=(const LegendreCoefficients&) = delete;
        LegendreCoefficients(LegendreCoefficients&&)                 = delete;
        LegendreCoefficients& operator=(LegendreCoefficients&&)      = delete;

        /** d_mu = lmax - mu + 1. */
        [[nodiscard]] usize block_dimension(usize mu) const;

        /** Flat mu-block of length (nmax + 1) * d_mu * d_mu. */
        [[nodiscard]] span<const f64> block(usize mu) const;

        /** The same block as a rank-3 [n, ell - mu, ell' - mu] view. */
        [[nodiscard]] MdArray<f64, 3> block_view(usize mu) const;

        /** One fused coefficient a_bar^mu_{n, ell ell'}. */
        [[nodiscard]] f64 coefficient(usize mu, usize n, usize ell, usize ell_prime) const;
    };

} // namespace fourier_sto

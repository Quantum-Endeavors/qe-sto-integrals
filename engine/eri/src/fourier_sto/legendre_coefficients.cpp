#include "fourier_sto/legendre_coefficients.hpp"
#include "hdf5_file.hpp"

#include <cmath>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace fourier_sto {

    namespace {

        constexpr std::string_view kExpectedFormatName =
            "fourier_sto_legendre_product_coefficients";
        constexpr i32 kSupportedFormatVersion = 2;

        /*
         * Load-time tolerance for |4*pi * a_bar_0 - I|. The coefficients are
         * generated with exact rational arithmetic followed by one float64
         * rounding (plus the float64 normalization recurrence); the shipped
         * L=22 archive measures 1.4e-15, so 5e-13 is a generous ceiling that
         * still rejects any archive with a broken normalization convention.
         */
        constexpr f64 kTZeroTolerance = 5.0e-13;

    } // namespace

    namespace {

        [[nodiscard]] CoefficientStorage load_storage(const std::filesystem::path& path) {
            CoefficientStorage storage;
            storage.file           = h5::open_file(path);
            const H5::H5File& file = storage.file;

            if (!h5::has_attribute(file, "/", "build_complete")
                || h5::read_int_attribute(file, "/", "build_complete") != 1) {
                throw std::runtime_error(
                    "coefficient archive build_complete is not 1 (incomplete build)");
            }

            std::vector<u64> shape;
            storage.values = h5::read_dataset<f64>(file, "coefficients/values", 1, shape);
            storage.mu_offsets =
                h5::read_dataset<i64>(file, "coefficients/mu_offsets", 1, shape);
            storage.mu_dimensions =
                h5::read_dataset<i32>(file, "coefficients/mu_dimensions", 1, shape);
            return storage;
        }

        [[nodiscard]] std::string read_format_name(const CoefficientStorage& storage) {
            std::string name =
                h5::read_string_attribute(storage.file, "/", "format_name");
            if (name != kExpectedFormatName) {
                throw std::runtime_error("unexpected coefficient-archive format name: " + name);
            }
            return name;
        }

        [[nodiscard]] i32 read_format_version(const CoefficientStorage& storage) {
            const i64 version =
                h5::read_int_attribute(storage.file, "/", "format_version");
            if (version != kSupportedFormatVersion) {
                throw std::runtime_error("unsupported coefficient-archive format version "
                                         + std::to_string(version) + "; expected "
                                         + std::to_string(kSupportedFormatVersion));
            }
            return static_cast<i32>(version);
        }

        [[nodiscard]] i32 read_generator_version(const CoefficientStorage& storage) {
            return static_cast<i32>(
                h5::read_int_attribute(storage.file, "/", "generator_version"));
        }

        [[nodiscard]] usize read_lmax(const CoefficientStorage& storage) {
            const i64 lmax = h5::read_int_attribute(storage.file, "/", "lmax");
            if (lmax < 0) {
                throw std::runtime_error("coefficient archive lmax is negative");
            }
            return static_cast<usize>(lmax);
        }

        [[nodiscard]] usize read_nmax(const CoefficientStorage& storage, usize lmax) {
            const i64 nmax = h5::read_int_attribute(storage.file, "/", "nmax");
            if (nmax < 0 || static_cast<usize>(nmax) != 2 * lmax) {
                throw std::runtime_error("coefficient archive nmax must equal 2*lmax");
            }
            return static_cast<usize>(nmax);
        }

        /**
         * Require the fused-normalization convention this reader implements,
         * declared by the typed markers on the metadata group. An archive
         * fusing 4*pi (or not fusing the N factors) is rejected.
         */
        void validate_convention(const CoefficientStorage& storage) {
            const H5::H5File& file = storage.file;
            if (!h5::has_attribute(file, "metadata", "harmonic_normalizations_are_fused")
                || h5::read_int_attribute(file, "metadata",
                                          "harmonic_normalizations_are_fused")
                       != 1) {
                throw std::runtime_error(
                    "coefficient archive does not declare fused spherical-harmonic "
                    "normalizations (harmonic_normalizations_are_fused != 1)");
            }
            if (!h5::has_attribute(file, "metadata", "four_pi_is_fused")
                || h5::read_int_attribute(file, "metadata", "four_pi_is_fused") != 0) {
                throw std::runtime_error(
                    "coefficient archive fuses 4*pi into the stored values; this reader "
                    "requires the explicit outside 4*pi convention (four_pi_is_fused = 0)");
            }
        }

        void validate_layout(usize lmax, usize nmax, span<const f64> values,
                             span<const i64> mu_offsets, span<const i32> mu_dimensions) {
            if (mu_offsets.size() != lmax + 2) {
                throw std::runtime_error("mu_offsets must have length lmax + 2");
            }
            if (mu_dimensions.size() != lmax + 1) {
                throw std::runtime_error("mu_dimensions must have length lmax + 1");
            }
            if (mu_offsets.front() != 0) {
                throw std::runtime_error("mu_offsets must begin with zero");
            }

            for (usize mu = 0; mu <= lmax; ++mu) {
                const usize dimension = lmax - mu + 1;
                if (mu_dimensions[mu] != static_cast<i32>(dimension)) {
                    throw std::runtime_error("mu_dimensions[" + std::to_string(mu)
                                             + "] must equal lmax - mu + 1");
                }

                const i64 begin = mu_offsets[mu];
                const i64 end   = mu_offsets[mu + 1];
                if (begin < 0 || end < begin) {
                    throw std::runtime_error("mu_offsets must be nonnegative and nondecreasing");
                }
                const usize expected_size = (nmax + 1) * dimension * dimension;
                if (static_cast<usize>(end - begin) != expected_size) {
                    throw std::runtime_error("mu block " + std::to_string(mu)
                                             + " has size " + std::to_string(end - begin)
                                             + "; expected " + std::to_string(expected_size));
                }
            }

            if (static_cast<usize>(mu_offsets.back()) != values.size()) {
                throw std::runtime_error(
                    "mu_offsets final offset does not match the coefficient count");
            }
        }

        [[nodiscard]] bool selection_rules_allow(usize mu, usize n, usize ell, usize ell_prime) {
            const usize difference = ell > ell_prime ? ell - ell_prime : ell_prime - ell;
            return mu <= std::min(ell, ell_prime) && difference <= n && n <= ell + ell_prime
                   && (ell + ell_prime + n) % 2 == 0;
        }

        void validate_values(const LegendreCoefficients& coefficients) {
            for (const f64 value : coefficients.values) {
                if (!std::isfinite(value)) {
                    throw std::runtime_error("coefficient archive contains NaN or infinity");
                }
            }

            for (usize mu = 0; mu <= coefficients.lmax; ++mu) {
                const auto  block     = coefficients.block_view(mu);
                const usize dimension = coefficients.block_dimension(mu);

                for (usize n = 0; n <= coefficients.nmax; ++n) {
                    for (usize row = 0; row < dimension; ++row) {
                        for (usize column = 0; column < dimension; ++column) {
                            const f64 value = block[n, row, column];

                            // The generator writes both (ell,ell') orders from
                            // one float64 value, so symmetry must hold exactly.
                            if (value != block[n, column, row]) {
                                throw std::runtime_error(
                                    "coefficient block is not symmetric in (ell, ell'): mu="
                                    + std::to_string(mu) + ", n=" + std::to_string(n));
                            }

                            if (!selection_rules_allow(mu, n, mu + row, mu + column)
                                && value != 0.0) {
                                throw std::runtime_error(
                                    "forbidden coefficient is nonzero: mu=" + std::to_string(mu)
                                    + ", n=" + std::to_string(n) + ", ell="
                                    + std::to_string(mu + row) + ", ell'="
                                    + std::to_string(mu + column));
                            }
                        }
                    }
                }

                // T(0) = I: j_0(0) = 1 and j_{n>0}(0) = 0, so the n = 0 layer
                // times the explicit outside 4*pi must be the identity.
                for (usize row = 0; row < dimension; ++row) {
                    for (usize column = 0; column < dimension; ++column) {
                        const f64 assembled = 4.0 * std::numbers::pi * block[0, row, column];
                        const f64 expected  = row == column ? 1.0 : 0.0;
                        if (!(std::abs(assembled - expected) <= kTZeroTolerance)) {
                            throw std::runtime_error(
                                "coefficient archive fails the T(0) = I identity: mu="
                                + std::to_string(mu) + ", ell=" + std::to_string(mu + row)
                                + ", ell'=" + std::to_string(mu + column)
                                + ", 4*pi*a_bar_0 = " + std::to_string(assembled));
                        }
                    }
                }
            }
        }

    } // namespace

    /*
     * Members initialize in declaration order — the storage owner first, then
     * every span built over it — mirroring PairCache.
     */
    LegendreCoefficients::LegendreCoefficients(const std::filesystem::path& path) :
        storage_(load_storage(path)),
        format_name(read_format_name(storage_)),
        format_version(read_format_version(storage_)),
        generator_version(read_generator_version(storage_)),
        lmax(read_lmax(storage_)),
        nmax(read_nmax(storage_, lmax)),
        values(storage_.values),
        mu_offsets(storage_.mu_offsets),
        mu_dimensions(storage_.mu_dimensions) {
        validate_convention(storage_);
        validate_layout(lmax, nmax, values, mu_offsets, mu_dimensions);
        validate_values(*this);
    }

    usize LegendreCoefficients::block_dimension(usize mu) const {
        if (mu > lmax) {
            throw std::out_of_range("mu is outside [0, lmax]");
        }
        return lmax - mu + 1;
    }

    span<const f64> LegendreCoefficients::block(usize mu) const {
        const usize dimension = block_dimension(mu);
        const usize begin     = static_cast<usize>(mu_offsets[mu]);
        const usize size      = (nmax + 1) * dimension * dimension;
        return values.subspan(begin, size);
    }

    MdArray<f64, 3> LegendreCoefficients::block_view(usize mu) const {
        const usize     dimension = block_dimension(mu);
        const auto      flat      = block(mu);
        return MdArray<f64, 3>(flat.data(), nmax + 1, dimension, dimension);
    }

    f64 LegendreCoefficients::coefficient(usize mu, usize n, usize ell, usize ell_prime) const {
        if (mu > lmax || n > nmax || ell < mu || ell > lmax || ell_prime < mu
            || ell_prime > lmax) {
            throw std::out_of_range("coefficient index is outside the stored ranges");
        }
        return block_view(mu)[n, ell - mu, ell_prime - mu];
    }

} // namespace fourier_sto

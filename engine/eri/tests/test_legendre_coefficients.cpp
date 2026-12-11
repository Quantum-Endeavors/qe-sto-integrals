#include "fourier_sto/legendre_coefficients.hpp"

#include <cmath>
#include <exception>
#include <filesystem>
#include <iostream>
#include <numbers>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace {

    using fourier_sto::LegendreCoefficients;

    constexpr int kSkipExitCode = 77;
    constexpr f64 kFourPi       = 4.0 * std::numbers::pi;

    /*
     * Values come from exact rational generation followed by one float64
     * rounding (times the float64-recurrence normalizations), so a few ulp is
     * the honest error scale for the low-order references.
     */
    constexpr f64 kReferenceTolerance = 1.0e-15;
    constexpr f64 kTZeroTolerance     = 5.0e-13;

    static_assert(std::is_const_v<
                  std::remove_reference_t<decltype(std::declval<LegendreCoefficients>().values)>>);
    static_assert(std::is_const_v<
                  std::remove_reference_t<decltype(std::declval<LegendreCoefficients>().lmax)>>);
    static_assert(
        std::is_const_v<
            std::remove_reference_t<decltype(std::declval<LegendreCoefficients>().mu_offsets)>>);

    static_assert(!std::is_copy_constructible_v<LegendreCoefficients>);
    static_assert(!std::is_copy_assignable_v<LegendreCoefficients>);
    static_assert(!std::is_move_constructible_v<LegendreCoefficients>);
    static_assert(!std::is_move_assignable_v<LegendreCoefficients>);

    int failures = 0;

    void expect(bool condition, std::string_view message) {
        if (!condition) {
            std::cerr << "FAILED: " << message << '\n';
            ++failures;
        }
    }

    void expect_close(f64 actual, f64 expected, f64 tolerance, std::string_view message) {
        if (!(std::abs(actual - expected) <= tolerance)) {
            std::cerr << "FAILED: " << message << " (actual " << actual << ", expected "
                      << expected << ")\n";
            ++failures;
        }
    }

    /**
     * Assemble T^m_{ell ell'}(0) with the one documented formula
     *
     *   T = 4*pi * sum_n a_bar * i^n * j_n(x),
     *
     * using j_0(0) = 1 and j_{n>0}(0) = 0. There is no other normalization
     * factor anywhere in this loop — a_bar already carries N_{ell mu} N_{ell' mu}.
     */
    [[nodiscard]] f64 assemble_t_zero(const LegendreCoefficients& coefficients, usize mu,
                                      usize ell, usize ell_prime) {
        f64 sum = 0.0;
        for (usize n = 0; n <= coefficients.nmax; ++n) {
            const f64 bessel_at_zero = n == 0 ? 1.0 : 0.0;
            sum += coefficients.coefficient(mu, n, ell, ell_prime) * bessel_at_zero;
        }
        return kFourPi * sum;
    }

    void check_t_zero_identity(const LegendreCoefficients& coefficients) {
        for (usize mu = 0; mu <= coefficients.lmax; ++mu) {
            for (usize ell = mu; ell <= coefficients.lmax; ++ell) {
                for (usize ell_prime = mu; ell_prime <= coefficients.lmax; ++ell_prime) {
                    const f64 assembled = assemble_t_zero(coefficients, mu, ell, ell_prime);
                    const f64 expected  = ell == ell_prime ? 1.0 : 0.0;
                    if (!(std::abs(assembled - expected) <= kTZeroTolerance)) {
                        std::cerr << "FAILED: T(0) identity at mu=" << mu << " ell=" << ell
                                  << " ell'=" << ell_prime << " (assembled " << assembled
                                  << ")\n";
                        ++failures;
                    }
                }
            }
        }
    }

    int run_valid(const std::filesystem::path& path) {
        const LegendreCoefficients coefficients{path};

        expect(coefficients.format_name == "fourier_sto_legendre_product_coefficients",
               "format name");
        expect(coefficients.format_version == 2, "format version 2");
        expect(coefficients.lmax == 1, "lmax 1");
        expect(coefficients.nmax == 2, "nmax 2");
        expect(coefficients.values.size() == 15, "15 stored values");
        expect(coefficients.block(0).size() == 12, "mu=0 block has 12 values");
        expect(coefficients.block_dimension(0) == 2 && coefficients.block_dimension(1) == 1,
               "block dimensions");

        // Low-order fused references (see the header formula):
        expect_close(coefficients.coefficient(0, 0, 0, 0), 1.0 / kFourPi, kReferenceTolerance,
                     "a_bar^0_{0,00} = 1/(4pi)");
        expect_close(coefficients.coefficient(0, 0, 1, 1), 1.0 / kFourPi, kReferenceTolerance,
                     "a_bar^0_{0,11} = 1/(4pi)");
        expect_close(coefficients.coefficient(0, 2, 1, 1), 1.0 / (2.0 * std::numbers::pi),
                     kReferenceTolerance, "a_bar^0_{2,11} = 1/(2pi)");
        expect_close(coefficients.coefficient(1, 0, 1, 1), 1.0 / kFourPi, kReferenceTolerance,
                     "a_bar^1_{0,11} = 1/(4pi)");
        expect_close(coefficients.coefficient(1, 2, 1, 1), -1.0 / kFourPi, kReferenceTolerance,
                     "a_bar^1_{2,11} = -1/(4pi)");

        expect(coefficients.coefficient(0, 1, 0, 1) == coefficients.coefficient(0, 1, 1, 0),
               "symmetry in (ell, ell')");
        expect(coefficients.block_view(0)[1, 0, 1] == coefficients.coefficient(0, 1, 0, 1),
               "block_view agrees with coefficient()");

        check_t_zero_identity(coefficients);

        return failures == 0 ? 0 : 1;
    }

    int run_reject(const std::filesystem::path& path, std::string_view needle) {
        try {
            const LegendreCoefficients coefficients{path};
        } catch (const std::exception& error) {
            const std::string_view what{error.what()};
            if (what.find(needle) == std::string_view::npos) {
                std::cerr << "rejected with unexpected message: \"" << what
                          << "\" (expected substring \"" << needle << "\")\n";
                return 1;
            }
            std::cout << "rejected as expected: " << what << '\n';
            return 0;
        }
        std::cerr << "malformed archive unexpectedly loaded: " << path << '\n';
        return 1;
    }

    int run_real(const std::filesystem::path& path, int lmax) {
        if (!std::filesystem::exists(path)) {
            std::cout << "SKIPPED: " << path << " is not present\n";
            return kSkipExitCode;
        }

        // Construction alone proves the format identity, dtypes, offsets,
        // finiteness, symmetry, selection-rule zeros, and the T(0) identity.
        const LegendreCoefficients coefficients{path};

        expect(coefficients.format_version == 2, "format version 2");
        expect(coefficients.lmax == lmax, "the archive's Lmax is the expected one");
        expect(coefficients.nmax == 2 * lmax, "nmax = 2*lmax");

        // The updated normalization identity, over every valid mu <= ell,
        // ell' <= Lmax: 4*pi * a_bar^mu_{0, ell ell'} = delta_{ell ell'}.
        check_t_zero_identity(coefficients);

        // Low-order fused references.
        expect_close(coefficients.coefficient(0, 0, 0, 0), 1.0 / kFourPi, kReferenceTolerance,
                     "a_bar^0_{0,00} = 1/(4pi)");
        expect_close(coefficients.coefficient(0, 0, 1, 1), 1.0 / kFourPi, kReferenceTolerance,
                     "a_bar^0_{0,11} = 1/(4pi)");
        expect_close(coefficients.coefficient(0, 2, 1, 1), 1.0 / (2.0 * std::numbers::pi),
                     kReferenceTolerance, "a_bar^0_{2,11} = 1/(2pi)");
        expect_close(coefficients.coefficient(1, 2, 1, 1), -1.0 / kFourPi, kReferenceTolerance,
                     "a_bar^1_{2,11} = -1/(4pi)");

        std::cout << "Lmax " << coefficients.lmax << ", " << coefficients.values.size()
                  << " fused coefficients validated\n";
        return failures == 0 ? 0 : 1;
    }

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: test_legendre_coefficients <valid|reject|real> <archive> "
                     "[substring | expected Lmax]\n";
        return 2;
    }
    const std::string_view      mode{argv[1]};
    const std::filesystem::path path{argv[2]};

    try {
        if (mode == "valid") {
            return run_valid(path);
        }
        if (mode == "reject") {
            if (argc < 4) {
                std::cerr << "reject mode needs the expected message substring\n";
                return 2;
            }
            return run_reject(path, argv[3]);
        }
        if (mode == "real") {
            if (argc < 4) {
                std::cerr << "real mode needs the expected Lmax\n";
                return 2;
            }
            return run_real(path, std::stoi(argv[3]));
        }
    } catch (const std::exception& error) {
        std::cerr << "unexpected exception: " << error.what() << '\n';
        return 1;
    }

    std::cerr << "unknown mode: " << mode << '\n';
    return 2;
}

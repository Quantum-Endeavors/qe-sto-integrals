#include "ft_eri/wigner.hpp"

#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace ft_eri {

    namespace {

        constexpr double kEndpointAngleTolerance       = 8.0 * std::numeric_limits<double>::epsilon();
        constexpr double kExtendedPrecisionAngleMargin = 0.01;

        [[nodiscard]] double parity(int exponent) noexcept {
            return (exponent % 2) ? -1.0 : 1.0;
        }

        /**
         * The whole (2l+1)^2 small-d matrix for a positive angle in one scalar
         * type: the per-element formula of rotation._small_d_grid, evaluated
         * element by element in the same operation order (the Python version is
         * the same arithmetic vectorized over the grid).
         */
        template<typename Real>
        [[nodiscard]] std::vector<double> small_d_grid(int ell, double beta) {
            const int  dimension = 2 * ell + 1;
            const Real half      = Real{0.5} * static_cast<Real>(beta);
            const Real half_sin  = std::sin(half);
            const Real half_cos  = std::cos(half);
            const Real cos_angle = std::cos(static_cast<Real>(beta));
            // sin(beta/2)^a and cos(beta/2)^b for every exponent the grid uses
            // (0..2 ell), each evaluated once with the same pow() call the
            // per-element form makes — identical values, (2l+1)^2 fewer calls.
            std::vector<Real> sin_powers(static_cast<size_t>(2 * ell + 1)), cos_powers(static_cast<size_t>(2 * ell + 1));
            for (int exponent = 0; exponent <= 2 * ell; ++exponent) {
                sin_powers[static_cast<size_t>(exponent)] = std::pow(half_sin, static_cast<Real>(exponent));
                cos_powers[static_cast<size_t>(exponent)] = std::pow(half_cos, static_cast<Real>(exponent));
            }
            std::vector<double> result(static_cast<size_t>(dimension) * dimension);
            for (int row = -ell; row <= ell; ++row) {
                for (int column = -ell; column <= ell; ++column) {
                    const int  a    = std::abs(row - column);
                    const int  b    = std::abs(row + column);
                    const int  q    = ell - (a + b) / 2;
                    const Real sign = (column >= row) ? Real{1} : ((column - row) % 2 == 0 ? Real{1} : Real{-1});
                    const Real a_f  = static_cast<Real>(a);
                    const Real b_f  = static_cast<Real>(b);
                    const Real q_f  = static_cast<Real>(q);
                    Real ratio = Real{1};
                    for (int j = 1; j <= a; ++j) {
                        ratio = ratio * ((q_f + b_f + static_cast<Real>(j)) / (q_f + static_cast<Real>(j)));
                    }
                    // Jacobi recurrence P_n^{(a,b)}(x) up to n = q.
                    Real previous = Real{1};
                    Real current  = Real{0.5} * ((a_f - b_f) + (a_f + b_f + Real{2}) * cos_angle);
                    Real value    = (q == 0) ? previous : current;
                    for (int n = 2; n <= q; ++n) {
                        const Real nf = static_cast<Real>(n);
                        const Real c0 = Real{2} * nf * (nf + a_f + b_f) * (Real{2} * nf + a_f + b_f - Real{2});
                        const Real c1 = (Real{2} * nf + a_f + b_f - Real{1})
                                        * ((Real{2} * nf + a_f + b_f) * (Real{2} * nf + a_f + b_f - Real{2}) * cos_angle
                                           + (a_f * a_f - b_f * b_f));
                        const Real c2 = Real{2} * (nf + a_f - Real{1}) * (nf + b_f - Real{1}) * (Real{2} * nf + a_f + b_f);
                        const Real next = (c1 * current - c2 * previous) / c0;
                        previous        = current;
                        current         = next;
                        value           = current;
                    }
                    const Real element = sign * std::sqrt(ratio) * sin_powers[static_cast<size_t>(a)]
                                         * cos_powers[static_cast<size_t>(b)] * value;
                    result[static_cast<size_t>(row + ell) * dimension + static_cast<size_t>(column + ell)] =
                        static_cast<double>(element);
                }
            }
            return result;
        }

    } // namespace

    std::vector<double> wigner_small_d(int ell, double angle) {
        if (ell < 0) {
            throw std::invalid_argument("ell must be non-negative");
        }
        const int  dimension = 2 * ell + 1;
        const bool negative  = angle < 0.0;
        const double beta    = std::abs(angle);
        std::vector<double> result;
        if (beta <= kEndpointAngleTolerance) {
            result.assign(static_cast<size_t>(dimension) * dimension, 0.0);
            for (int i = 0; i < dimension; ++i) {
                result[static_cast<size_t>(i) * dimension + i] = 1.0;
            }
            return result;
        }
        if (std::abs(beta - std::numbers::pi) <= kEndpointAngleTolerance) {
            result.assign(static_cast<size_t>(dimension) * dimension, 0.0);
            for (int row = -ell; row <= ell; ++row) {
                result[static_cast<size_t>(row + ell) * dimension + static_cast<size_t>(-row + ell)] = parity(ell - row);
            }
            return result; // identical for +pi and -pi
        }
        if (beta >= kExtendedPrecisionAngleMargin && beta <= std::numbers::pi - kExtendedPrecisionAngleMargin) {
            result = small_d_grid<double>(ell, beta);
        } else {
            result = small_d_grid<long double>(ell, beta);
        }
        if (negative) {
            for (int row = -ell; row <= ell; ++row) {
                for (int column = -ell; column <= ell; ++column) {
                    if ((row - column) % 2 != 0) {
                        result[static_cast<size_t>(row + ell) * dimension + static_cast<size_t>(column + ell)] *= -1.0;
                    }
                }
            }
        }
        return result;
    }

    std::vector<Complex> real_to_complex_matrix(int ell) {
        if (ell < 0) {
            throw std::invalid_argument("ell must be non-negative");
        }
        const int            dimension = 2 * ell + 1;
        std::vector<Complex> matrix(static_cast<size_t>(dimension) * dimension, Complex{0.0, 0.0});
        const auto at = [&](int row, int column) -> Complex& {
            return matrix[static_cast<size_t>(row) * dimension + static_cast<size_t>(column)];
        };
        at(ell, ell) = Complex{1.0, 0.0};
        const double inverse_sqrt2 = 1.0 / std::sqrt(2.0);
        for (int q = 1; q <= ell; ++q) {
            const double phase = (q % 2) ? -1.0 : 1.0;
            at(ell + q, ell + q) = Complex{phase * inverse_sqrt2, 0.0};
            at(ell + q, ell - q) = Complex{0.0, -phase * inverse_sqrt2};
            at(ell - q, ell + q) = Complex{inverse_sqrt2, 0.0};
            at(ell - q, ell - q) = Complex{0.0, inverse_sqrt2};
        }
        return matrix;
    }

    std::array<double, 2> alignment_angles(const double* direction) {
        const double x = direction[0], y = direction[1], z = direction[2];
        if (x == 0.0 && y == 0.0 && z == 0.0) {
            throw std::invalid_argument("alignment direction must be nonzero");
        }
        const double alpha = (x == 0.0 && y == 0.0) ? 0.0 : std::atan2(y, x);
        const double beta  = std::atan2(std::hypot(x, y), z);
        return {alpha, beta};
    }

    std::vector<Complex> complex_harmonic_rotation(int ell, const double* direction) {
        const auto [alpha, beta]      = alignment_angles(direction);
        const std::vector<double> small_d = wigner_small_d(ell, -beta);
        const int                 dimension = 2 * ell + 1;
        std::vector<Complex>      rotation(static_cast<size_t>(dimension) * dimension);
        for (int m = -ell; m <= ell; ++m) {
            // np.exp(1j * alpha * m): exp of a purely imaginary argument.
            const Complex azimuthal = std::exp(Complex{0.0, alpha * static_cast<double>(m)});
            for (int s = -ell; s <= ell; ++s) {
                const size_t index = static_cast<size_t>(s + ell) * dimension + static_cast<size_t>(m + ell);
                rotation[index]    = small_d[index] * azimuthal;
            }
        }
        return rotation;
    }

    std::vector<Complex> real_to_u_matrix(int ell, const double* direction) {
        static constexpr Complex kMinusIPowers[4] = {Complex{1.0, 0.0}, Complex{0.0, -1.0}, Complex{-1.0, 0.0},
                                                     Complex{0.0, 1.0}};
        const std::vector<Complex> rotation = complex_harmonic_rotation(ell, direction);
        const std::vector<Complex> c        = real_to_complex_matrix(ell);
        const int                  dimension = 2 * ell + 1;
        std::vector<Complex>       out(static_cast<size_t>(dimension) * dimension);
        const Complex              phase = kMinusIPowers[ell % 4];
        for (int row = 0; row < dimension; ++row) {
            for (int column = 0; column < dimension; ++column) {
                Complex sum{0.0, 0.0};
                for (int k = 0; k < dimension; ++k) {
                    sum += rotation[static_cast<size_t>(row) * dimension + k] * c[static_cast<size_t>(k) * dimension + column];
                }
                out[static_cast<size_t>(row) * dimension + column] = phase * sum;
            }
        }
        return out;
    }

    std::vector<double> real_harmonic_rotation(int ell, const double* direction) {
        if (ell < 0) {
            throw std::invalid_argument("ell must be non-negative");
        }
        const std::vector<Complex> s = complex_harmonic_rotation(ell, direction);
        const std::vector<Complex> c = real_to_complex_matrix(ell);
        const int                  d = 2 * ell + 1;
        // Rreal = B S^T B^dagger with B = C^T:  R[m][m'] = sum_{k,j} C[k][m] S[j][k] conj(C[j][m']).
        std::vector<Complex> temp(static_cast<size_t>(d) * d); // (B S^T)[m][j] = sum_k C[k][m] S[j][k]
        for (int m = 0; m < d; ++m) {
            for (int j = 0; j < d; ++j) {
                Complex sum{0.0, 0.0};
                for (int k = 0; k < d; ++k) {
                    sum += c[static_cast<size_t>(k) * d + m] * s[static_cast<size_t>(j) * d + k];
                }
                temp[static_cast<size_t>(m) * d + j] = sum;
            }
        }
        std::vector<double> result(static_cast<size_t>(d) * d);
        double              imaginary = 0.0;
        for (int m = 0; m < d; ++m) {
            for (int mp = 0; mp < d; ++mp) {
                Complex sum{0.0, 0.0};
                for (int j = 0; j < d; ++j) {
                    sum += temp[static_cast<size_t>(m) * d + j] * std::conj(c[static_cast<size_t>(j) * d + mp]);
                }
                imaginary = std::max(imaginary, std::abs(sum.imag()));
                result[static_cast<size_t>(m) * d + mp] = sum.real();
            }
        }
        if (imaginary > 1e-12) {
            throw std::runtime_error("real harmonic rotation has imaginary part " + std::to_string(imaginary));
        }
        return result;
    }

    std::vector<int64_t> rotation_l_offsets(int lmax) {
        if (lmax < 0) {
            throw std::invalid_argument("lmax must be non-negative");
        }
        std::vector<int64_t> offsets(static_cast<size_t>(lmax) + 2, 0);
        for (int degree = 0; degree <= lmax; ++degree) {
            offsets[static_cast<size_t>(degree) + 1] = offsets[static_cast<size_t>(degree)] + (2 * degree + 1) * (2 * degree + 1);
        }
        return offsets;
    }

    std::vector<Complex> rotation_record(const double* direction, int lmax) {
        const std::vector<int64_t> offsets = rotation_l_offsets(lmax);
        std::vector<Complex>       row(static_cast<size_t>(offsets.back()));
        for (int degree = 0; degree <= lmax; ++degree) {
            const std::vector<Complex> block = real_to_u_matrix(degree, direction);
            std::copy(block.begin(), block.end(), row.begin() + offsets[static_cast<size_t>(degree)]);
        }
        return row;
    }

    std::vector<int64_t> frame_column_offsets(int lmax, int m_max) {
        std::vector<int64_t> offsets(static_cast<size_t>(lmax) + 2, 0);
        for (int ell = 0; ell <= lmax; ++ell) {
            offsets[static_cast<size_t>(ell) + 1] = offsets[static_cast<size_t>(ell)] + (2 * ell + 1) * (2 * m_max + 1);
        }
        return offsets;
    }

    std::vector<double> frame_rotation_columns(const double* direction, int lmax, int m_max) {
        const std::vector<int64_t> offsets = frame_column_offsets(lmax, m_max);
        std::vector<double>        out(static_cast<size_t>(offsets.back()), 0.0);
        const int                  width = 2 * m_max + 1;
        for (int ell = 0; ell <= lmax; ++ell) {
            const std::vector<double> rotation = real_harmonic_rotation(ell, direction); // [m][m']
            const int                 d        = 2 * ell + 1;
            const int                 low      = std::max(-ell, -m_max);
            const int                 high     = std::min(ell, m_max);
            double* block = out.data() + offsets[static_cast<size_t>(ell)];
            for (int m = 0; m < d; ++m) {
                for (int mp = low; mp <= high; ++mp) {
                    block[static_cast<size_t>(m) * width + static_cast<size_t>(mp + m_max)] =
                        rotation[static_cast<size_t>(m) * d + static_cast<size_t>(mp + ell)];
                }
            }
        }
        return out;
    }

} // namespace ft_eri

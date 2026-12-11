#pragma once

/*
 * Host-side analytic harmonic rotations.
 *
 * Conventions (docs/conventions.md):
 *  - Wigner small-d via the Jacobi-polynomial representation
 *        d^(l)_{rc}(beta) = xi_{rc} sqrt(q!(q+a+b)!/((q+a)!(q+b)!))
 *                           sin(beta/2)^a cos(beta/2)^b P_q^{(a,b)}(cos beta),
 *    a = |r-c|, b = |r+c|, q = l-(a+b)/2, xi = 1 for c >= r else (-1)^(c-r),
 *    with the three-term recurrence for P_q; float64 for angles well inside
 *    (0, pi), 80-bit long double within 0.01 of an endpoint, exact endpoint
 *    matrices; d(-beta) = (-1)^(r-c) d(beta).
 *  - C^(l): real -> complex basis change of the package's real harmonics.
 *  - Alignment Q_D = R_y(-beta) R_z(-alpha) with alpha = 0 on the poles;
 *    S^(l)_{sm} = d^(l)_{sm}(-beta) e^{i m alpha}.
 *  - G^(l)(D_hat) = (-i)^l S^(l) C^(l)  (directed rotation records);
 *    Rreal^(l)(Q) = C^T S^T conj(C)   (real Wigner matrix of a frame).
 */

#include <array>
#include <complex>
#include <cstdint>
#include <vector>

namespace ft_eri {

    using Complex = std::complex<double>;

    /** d^(l)_{rc}(angle), rows r and columns c ascending -l..l, row-major (2l+1)^2. */
    [[nodiscard]] std::vector<double> wigner_small_d(int ell, double angle);

    /** C^(l): rows complex m, columns real signed index, both ascending -l..l. */
    [[nodiscard]] std::vector<Complex> real_to_complex_matrix(int ell);

    /** (alpha, beta) of a unit (or any nonzero) vector; alpha = 0 on the poles. */
    [[nodiscard]] std::array<double, 2> alignment_angles(const double* direction);

    /** S^(l)(Q_D): d^(l)(-beta) with the azimuthal phase e^{i m alpha} on the columns. */
    [[nodiscard]] std::vector<Complex> complex_harmonic_rotation(int ell, const double* direction);

    /** G^(l)(D_hat) = (-i)^l S^(l) C^(l), row-major (2l+1)^2. */
    [[nodiscard]] std::vector<Complex> real_to_u_matrix(int ell, const double* direction);

    /** Rreal^(l)(Q) for the alignment rotation of `direction`: rows global m, columns frame m'. */
    [[nodiscard]] std::vector<double> real_harmonic_rotation(int ell, const double* direction);

    /** Degree-major offsets of the (2l+1)^2 blocks: [lmax + 2]. */
    [[nodiscard]] std::vector<int64_t> rotation_l_offsets(int lmax);

    /** One directed record: every G^(l), l <= lmax, flattened degree-major. */
    [[nodiscard]] std::vector<Complex> rotation_record(const double* direction, int lmax);

    /** Offsets of the per-degree [2L+1][2 m_max+1] frame column blocks: [lmax + 2]. */
    [[nodiscard]] std::vector<int64_t> frame_column_offsets(int lmax, int m_max);

    /** Rreal^(L)(Q_f)[m, M'] for |M'| <= m_max, all L <= lmax, flattened per frame_column_offsets. */
    [[nodiscard]] std::vector<double> frame_rotation_columns(const double* direction, int lmax, int m_max);

} // namespace ft_eri

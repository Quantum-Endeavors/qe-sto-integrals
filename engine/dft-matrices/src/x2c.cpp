#include "sto_dft/x2c.hpp"

#include <cblas.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>

extern "C" void dsyevd_(const char* jobz, const char* uplo, const int* n, double* a, const int* lda, double* w, double* work,
                        const int* lwork, int* iwork, const int* liwork, int* info);

namespace sto_dft {

    namespace {

        /** Row-major. */
        struct Matrix {
            usize    rows, columns;
            vec<f64> a;

            Matrix(usize r, usize c) : rows(r), columns(c), a(r * c, 0.0) { }
            Matrix(usize n, std::span<const f64> values) : rows(n), columns(n), a(values.begin(), values.end()) { }
            f64&       operator()(usize i, usize j) { return a[i * columns + j]; }
            const f64& operator()(usize i, usize j) const { return a[i * columns + j]; }
        };

        Matrix product(const Matrix& a, const Matrix& b, bool transpose_a = false, bool transpose_b = false) {
            const usize rows = transpose_a ? a.columns : a.rows, inner = transpose_a ? a.rows : a.columns;
            Matrix      c(rows, transpose_b ? b.rows : b.columns);
            cblas_dgemm(CblasRowMajor, transpose_a ? CblasTrans : CblasNoTrans, transpose_b ? CblasTrans : CblasNoTrans,
                        static_cast<int>(rows), static_cast<int>(c.columns), static_cast<int>(inner), 1.0, a.a.data(),
                        static_cast<int>(a.columns), b.a.data(), static_cast<int>(b.columns), 0.0, c.a.data(), static_cast<int>(c.columns));
            return c;
        }

        Matrix product(const Matrix& a, const Matrix& b, const Matrix& c) { return product(product(a, b), c); }

        /** a + factor * b */
        Matrix sum(Matrix a, const Matrix& b, f64 factor = 1.0) {
            cblas_daxpy(static_cast<int>(a.a.size()), factor, b.a.data(), 1, a.a.data(), 1);
            return a;
        }

        /** a + a^T */
        Matrix with_transpose(const Matrix& a) {
            Matrix out(a.rows, a.rows);
            for (usize i = 0; i < a.rows; ++i)
                for (usize j = 0; j < a.rows; ++j) out(i, j) = a(i, j) + a(j, i);
            return out;
        }

        struct Eigen {
            vec<f64> values;  // ascending
            Matrix   vectors; // in columns
        };

        Eigen eigen(const Matrix& a) {
            const int n = static_cast<int>(a.rows);
            Matrix    v(a.rows, a.rows);
            for (usize i = 0; i < a.rows; ++i)
                for (usize j = 0; j < a.rows; ++j) v(i, j) = 0.5 * (a(i, j) + a(j, i));
            vec<f64> values(a.rows), work(1);
            vec<int> integers(1);
            int      size = -1, integer_size = -1, info = 0;
            dsyevd_("V", "U", &n, v.a.data(), &n, values.data(), work.data(), &size, integers.data(), &integer_size, &info);
            size         = static_cast<int>(work[0]);
            integer_size = integers[0];
            work.resize(static_cast<usize>(size));
            integers.resize(static_cast<usize>(integer_size));
            dsyevd_("V", "U", &n, v.a.data(), &n, values.data(), work.data(), &size, integers.data(), &integer_size, &info);
            if (info != 0) throw std::runtime_error("the eigenvalues of a matrix did not converge");
            for (usize i = 0; i < a.rows; ++i) // LAPACK's columns are our rows
                for (usize j = 0; j < i; ++j) std::swap(v(i, j), v(j, i));
            return {std::move(values), std::move(v)};
        }

        /** V f(values) V^T */
        Matrix function_of(const Eigen& e, const std::function<f64(f64)>& f) {
            Matrix scaled = e.vectors;
            for (usize i = 0; i < scaled.rows; ++i)
                for (usize j = 0; j < scaled.columns; ++j) scaled(i, j) *= f(e.values[j]);
            return product(scaled, e.vectors, false, true);
        }

        f64 inverse_root(f64 x) { return 1.0 / std::sqrt(x); }
        // (f(x) - f(y)) / (x - y), written without the difference
        f64 divided_root(f64 x, f64 y) { return 1.0 / (std::sqrt(x) + std::sqrt(y)); }
        f64 divided_inverse_root(f64 x, f64 y) { return -1.0 / (std::sqrt(x * y) * (std::sqrt(x) + std::sqrt(y))); }

        /** The G' with tr(G' dA) = tr(G df(A)), for symmetric G and the divided differences of f. */
        Matrix pull_back(const Eigen& e, const Matrix& g, f64 (*divided)(f64, f64)) {
            Matrix inner = product(product(e.vectors, g, true), e.vectors);
            for (usize i = 0; i < inner.rows; ++i)
                for (usize j = 0; j < inner.columns; ++j) inner(i, j) *= divided(e.values[i], e.values[j]);
            return product(product(e.vectors, inner), e.vectors, false, true);
        }

        Eigen positive(const Matrix& a, const char* name) {
            Eigen e = eigen(a);
            if (!(e.values.front() > 1e-14 * e.values.back()))
                throw std::invalid_argument(std::string{"the basis is linearly dependent ("} + name + " is not positive definite)");
            return e;
        }

        /**
         * Everything on the way to H_x2c. In the orthonormalized basis of large and small components, M = B N B with
         * N = [V, T; T, W/4c^2 - T] and B = diag(S^(-1/2), (T/2c^2)^(-1/2)). Its upper solutions (A; B') with energies E give
         * P = A A^T, G = A E A^T and H_x2c = S^(1/2) P^(-1/2) G P^(-1/2) S^(1/2).
         */
        struct Steps {
            usize  n;
            f64    four_c2;
            Eigen  s, t; // of S and T/2c^2
            Matrix root, b, middle;
            Eigen  dirac;
            Matrix energy; // G
            Eigen  p;
            Matrix p_inverse_root, inner; // P^(-1/2) G P^(-1/2)

            explicit Steps(const X2cMatrices& m) :
                n(static_cast<usize>(std::lround(std::sqrt(static_cast<f64>(m.overlap.size()))))), four_c2(4.0 * m.speed_of_light * m.speed_of_light),
                s(positive(checked(n, m.overlap), "S")), t(positive(small_metric(checked(n, m.kinetic)), "T")), root(function_of(s, [](f64 x) { return std::sqrt(x); })),
                b(diagonal_blocks(function_of(s, inverse_root), function_of(t, inverse_root))),
                middle(dirac_matrix(checked(n, m.attraction), checked(n, m.kinetic), checked(n, m.w))), dirac(eigen(product(b, middle, b))),
                energy(large_part([this](usize k) { return dirac.values[k]; })), p(eigen(large_part([](usize) { return 1.0; }))),
                p_inverse_root(function_of(p, inverse_root)), inner(product(p_inverse_root, energy, p_inverse_root)) { }

            static Matrix checked(usize n, const vec<f64>& values) {
                if (n == 0 || values.size() != n * n) throw std::invalid_argument("S, T, V and W have different sizes");
                return Matrix{n, values};
            }

            [[nodiscard]] Matrix small_metric(Matrix kinetic) const {
                for (f64& x : kinetic.a) x *= 2.0 / four_c2;
                return kinetic;
            }

            static Matrix diagonal_blocks(const Matrix& large, const Matrix& small) {
                const usize n = large.rows;
                Matrix      out(2 * n, 2 * n);
                for (usize i = 0; i < n; ++i)
                    for (usize j = 0; j < n; ++j) {
                        out(i, j)         = large(i, j);
                        out(n + i, n + j) = small(i, j);
                    }
                return out;
            }

            [[nodiscard]] Matrix dirac_matrix(const Matrix& v, const Matrix& kinetic, const Matrix& w) const {
                Matrix out(2 * n, 2 * n);
                for (usize i = 0; i < n; ++i)
                    for (usize j = 0; j < n; ++j) {
                        out(i, j)     = v(i, j);
                        out(i, n + j) = out(n + i, j) = kinetic(i, j);
                        out(n + i, n + j)             = w(i, j) / four_c2 - kinetic(i, j);
                    }
                return out;
            }

            /** A f A^T over the electronic solutions. */
            template<typename F>
            [[nodiscard]] Matrix large_part(F&& f) const {
                Matrix a(n, n), scaled(n, n);
                for (usize i = 0; i < n; ++i)
                    for (usize k = 0; k < n; ++k) {
                        a(i, k)      = dirac.vectors(i, n + k);
                        scaled(i, k) = a(i, k) * f(n + k);
                    }
                return product(scaled, a, false, true);
            }
        };

    } // namespace

    vec<f64> x2c_hamiltonian(const X2cMatrices& m) {
        const Steps x{m};
        return product(x.root, x.inner, x.root).a;
    }

    X2cDensities x2c_densities(const X2cMatrices& m, std::span<const f64> density) {
        const Steps x{m};
        const usize n = x.n;
        if (density.size() != n * n) throw std::invalid_argument("the density matrix has the wrong size");
        const Matrix d{n, density};

        // Backwards through the steps. What is called g_x satisfies tr(g_x dx) = the change of tr(D H_x2c).
        const Matrix orthonormal = product(x.root, d, x.root);
        const Matrix g_energy    = product(x.p_inverse_root, orthonormal, x.p_inverse_root);
        const Matrix g_p         = pull_back(x.p, with_transpose(product(x.energy, x.p_inverse_root, orthonormal)), divided_inverse_root);

        // P and G are the large-component blocks of theta(M) and M theta(M), theta selecting the electronic solutions: their
        // divided differences vanish between two positronic ones, and the gap between the two kinds is at least about 2c^2.
        Matrix large(n, 2 * n);
        std::copy_n(x.dirac.vectors.a.begin(), large.a.size(), large.a.begin());
        const Matrix of_p = product(product(large, g_p, true), large), of_energy = product(product(large, g_energy, true), large);
        Matrix       g_solutions(2 * n, 2 * n);
        for (usize i = n; i < 2 * n; ++i) {
            for (usize j = n; j < 2 * n; ++j) g_solutions(i, j) = of_energy(i, j);
            for (usize j = 0; j < n; ++j) {
                const f64 e       = x.dirac.values[i];
                g_solutions(i, j) = g_solutions(j, i) = (of_p(i, j) + e * of_energy(i, j)) / (e - x.dirac.values[j]);
            }
        }
        const Matrix g_dirac  = product(product(x.dirac.vectors, g_solutions), x.dirac.vectors, false, true);
        const Matrix g_middle = product(x.b, g_dirac, x.b);
        const Matrix g_b      = with_transpose(product(x.middle, x.b, g_dirac));

        const auto block = [n](const Matrix& a, usize row, usize column) {
            Matrix out(n, n);
            for (usize i = 0; i < n; ++i)
                for (usize j = 0; j < n; ++j) out(i, j) = 0.5 * (a(row + i, column + j) + a(column + j, row + i));
            return out;
        };
        const Matrix small = block(g_middle, n, n), metric = pull_back(x.t, block(g_b, n, n), divided_inverse_root);
        const Matrix mixed = block(g_middle, 0, n);
        X2cDensities out;
        out.overlap    = sum(pull_back(x.s, block(g_b, 0, 0), divided_inverse_root),
                             pull_back(x.s, with_transpose(product(x.inner, x.root, d)), divided_root)).a;
        out.kinetic    = sum(sum(with_transpose(mixed), small, -1.0), metric, 2.0 / x.four_c2).a;
        out.attraction = block(g_middle, 0, 0).a;
        out.w          = small.a;
        for (f64& value : out.w) value /= x.four_c2;
        return out;
    }

} // namespace sto_dft

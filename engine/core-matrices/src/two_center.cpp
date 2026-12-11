#include "sto_core/two_center.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numbers>
#include <tuple>

#include "sto_core/gauss_legendre.hpp"
#include "sto_core/spherical_harmonics.hpp"

#ifdef STO_CORE_HAVE_OPENMP
#include <omp.h>
#endif

namespace sto_core {

namespace {

double factorial(int n) {
    double f = 1.0;
    for (int i = 2; i <= n; ++i) f *= i;
    return f;
}

// Polynomial in two variables (u, w below): c[i * ne + j] multiplies u^i w^j.
struct Poly {
    int nx = 1, ne = 1;
    std::vector<double> c{1.0};

    static Poly make(int nx, int ne, std::initializer_list<double> values) {
        Poly p;
        p.nx = nx;
        p.ne = ne;
        p.c.assign(values);
        return p;
    }
    double at(int i, int j) const { return c[static_cast<size_t>(i) * ne + j]; }
};

Poly mul(const Poly& a, const Poly& b) {
    Poly out;
    out.nx = a.nx + b.nx - 1;
    out.ne = a.ne + b.ne - 1;
    out.c.assign(static_cast<size_t>(out.nx) * out.ne, 0.0);
    for (int i = 0; i < a.nx; ++i)
        for (int j = 0; j < a.ne; ++j) {
            const double v = a.at(i, j);
            if (v == 0.0) continue;
            for (int k = 0; k < b.nx; ++k)
                for (int l = 0; l < b.ne; ++l) out.c[static_cast<size_t>(i + k) * out.ne + j + l] += v * b.at(k, l);
        }
    return out;
}

Poly power(const Poly& a, int k) {
    Poly out;
    for (int i = 0; i < k; ++i) out = mul(out, a);
    return out;
}

void add_scaled(Poly& acc, const Poly& b, double scale) {
    if (b.nx > acc.nx || b.ne > acc.ne) {
        Poly grown;
        grown.nx = std::max(acc.nx, b.nx);
        grown.ne = std::max(acc.ne, b.ne);
        grown.c.assign(static_cast<size_t>(grown.nx) * grown.ne, 0.0);
        for (int i = 0; i < acc.nx; ++i)
            for (int j = 0; j < acc.ne; ++j) grown.c[static_cast<size_t>(i) * grown.ne + j] = acc.at(i, j);
        acc = std::move(grown);
    }
    for (int i = 0; i < b.nx; ++i)
        for (int j = 0; j < b.ne; ++j) acc.c[static_cast<size_t>(i) * acc.ne + j] += scale * b.at(i, j);
}

Poly bilinear(double c00, double c10, double c01, double c11 = 0.0) { return Poly::make(2, 2, {c00, c01, c10, c11}); }

// xi +- eta, 1 + xi eta, xi eta - 1 and rho^2 / s^2 as polynomials in (u, w) with xi = 1 + u.
// Centre expansion (small |q|, e^(-q eta) not peaked): w = eta. Corner expansion (large |q|):
// eta = sigma (1 - w), sigma = -sign(q), about the corner (xi, eta) = (1, sigma) where the
// integrand peaks -- there it vanishes to high order, which the plain expansion would only
// produce by cancellation (up to 1e-10 for f functions on Z = 118 against Z = 53).
struct Bases {
    Poly r_a, r_b, z_a, z_b, rho2;
};

Bases make_bases(bool centre, double sigma) {
    const Poly u_term = Poly::make(3, 1, {0, 2, 1}); // xi^2 - 1 = u (u + 2)
    if (centre)
        return {bilinear(1, 1, 1), bilinear(1, 1, -1), bilinear(1, 0, 1, 1), bilinear(-1, 0, 1, 1),
                mul(u_term, Poly::make(1, 3, {1, 0, -1}))};
    return {bilinear(1 + sigma, 1, -sigma), bilinear(1 - sigma, 1, sigma), bilinear(1 + sigma, sigma, -sigma, -sigma),
            bilinear(sigma - 1, sigma, -sigma, -sigma), mul(u_term, Poly::make(1, 3, {0, 2, -1}))}; // 1 - eta^2 = w (2 - w)
}

// Below this |q| the eta expansion is about eta = 0, above it about the peak. Measured over the
// shipped basis sets: the two are equally good at |q| ~ 4-8 and 100x worse on the wrong side.
constexpr double kCentreQMax = 4.0;

// d^m P_l / dx^m = sum_k c_k x^(l - m - 2k), so r^l Pbar_l^m(z/r) = rho^m sum_k c_k z^(l-m-2k) r^(2k)
// (Pbar without the Condon-Shortley phase, as in the pipeline's real harmonics).
double legendre_derivative_coefficient(int l, int m, int k) {
    double c = (k % 2 ? -1.0 : 1.0) * factorial(l) / (factorial(k) * factorial(l - k)) * factorial(2 * l - 2 * k)
               / (factorial(l) * factorial(l - 2 * k)) / std::ldexp(1.0, l);
    return c * factorial(l - 2 * k) / factorial(l - 2 * k - m);
}

// Y^R_{l,+-m} = K(l, m) Pbar_l^m(cos theta) {cos, sin}(m phi).
double harmonic_factor(int l, int m) {
    double k = std::sqrt((2.0 * l + 1.0) / (4.0 * std::numbers::pi) * factorial(l - m) / factorial(l + m));
    return m ? std::numbers::sqrt2 * k : k;
}

// The polynomial part of r^(n-1-l) * r^l Pbar_l^m about center A (`on_a`) or B, in units of s.
Poly radial_angular(int n_eff, int l, int m, bool on_a, const Bases& bases) {
    const Poly& r = on_a ? bases.r_a : bases.r_b;
    const Poly& z = on_a ? bases.z_a : bases.z_b;
    Poly pi;
    pi.c[0] = 0.0;
    for (int k = 0; k <= (l - m) / 2; ++k)
        add_scaled(pi, mul(power(z, l - m - 2 * k), power(r, 2 * k)), legendre_derivative_coefficient(l, m, k));
    // r^(n-1-l) times the volume element's matching factor (xi +- eta): together r^(n-l) / s^(n-1-l),
    // which stays polynomial for n - 1 - l = -1 (the kinetic term's r_B^-1).
    return mul(pi, power(r, n_eff - l));
}

// int_0^inf u^i e^(-p u) du = i! / p^(i+1).
void u_moments(int imax, double p, std::vector<double>& out) {
    out.resize(imax + 1);
    out[0] = 1.0 / p;
    for (int i = 1; i <= imax; ++i) out[i] = out[i - 1] * i / p;
}

// e^-|q| int_-1^1 eta^j e^(-q eta) d eta by its power series (centre expansion, |q| < kCentreQMax).
void eta_moments(int jmax, double q, std::vector<double>& out) {
    out.resize(jmax + 1);
    const double aq = std::abs(q), damp = std::exp(-aq);
    for (int j = 0; j <= jmax; ++j) {
        double sum = 0.0, term = 1.0;
        for (int k = 0; k < 4000; ++k) {
            if ((j + k) % 2 == 0) sum += term * 2.0 / (j + k + 1);
            term *= -q / (k + 1);
            if (k > aq + 30 && std::abs(term) < 1e-18 * std::abs(sum)) break;
        }
        out[j] = sum * damp;
    }
}

// int_0^2 w^j e^(-a w) dw, a >= 0 (corner expansion); every term positive in both branches.
void w_moments(int jmax, double a, std::vector<double>& out) {
    out.resize(jmax + 1);
    const double x = 2.0 * a, damp = std::exp(-x);
    if (x <= 50.0 + jmax) {
        // gamma(j+1, x) / a^(j+1) = 2^(j+1) e^-x sum_k x^k / ((j+1)(j+2)...(j+1+k))
        for (int j = 0; j <= jmax; ++j) {
            double sum = 0.0, term = 1.0 / (j + 1);
            for (int k = 1; term >= 1e-17 * sum; ++k) {
                sum += term;
                term *= x / (j + 1 + k);
            }
            out[j] = std::ldexp(damp * sum, j + 1);
        }
        return;
    }
    // j!/a^(j+1) (1 - e^-x sum_{k<=j} x^k/k!); the subtracted tail is below e^-x x^j / j! << 1.
    double head = 0.0, term = 1.0, fact_over = 1.0 / a;
    for (int j = 0; j <= jmax; ++j) {
        head += term;
        term *= x / (j + 1);
        out[j] = fact_over * (1.0 - damp * head);
        fact_over *= (j + 1) / a;
    }
}

// Pair-frame integral of [r_A^(na-1) e^(-za r_A) Y_{la,m}(A)] [r_B^(nb-1) e^(-zb r_B) Y_{lb,m}(B)]
// (same signed m on both, |m| = m here), unnormalized radially. A sits at z = -R/2, B at +R/2.
double local_integral(int na, int la, double za, int nb, int lb, double zb, int m, double R) {
    const double s = 0.5 * R;
    const double p = s * (za + zb), q = s * (za - zb);
    const double damp = std::exp(-p + std::abs(q));
    if (damp == 0.0) return 0.0;
    // e^(-p xi - q eta) = e^(-p + |q|) e^(-p u) x (e^(-|q|) e^(-q eta), or e^(-|q| w) at a corner).
    const bool centre = std::abs(q) < kCentreQMax;
    const Bases bases = make_bases(centre, q > 0.0 ? -1.0 : 1.0);
    Poly poly = mul(mul(radial_angular(na, la, m, true, bases), radial_angular(nb, lb, m, false, bases)),
                    power(bases.rho2, m));
    std::vector<double> a, b;
    u_moments(poly.nx - 1, p, a);
    if (centre)
        eta_moments(poly.ne - 1, q, b);
    else
        w_moments(poly.ne - 1, std::abs(q), b);
    double sum = 0.0;
    for (int i = 0; i < poly.nx; ++i) {
        double row = 0.0;
        for (int j = 0; j < poly.ne; ++j) row += poly.at(i, j) * b[j];
        sum += a[i] * row;
    }
    const double phi = m == 0 ? 2.0 * std::numbers::pi : std::numbers::pi;
    return sum * damp * std::pow(s, na + nb + 1) * phi * harmonic_factor(la, m) * harmonic_factor(lb, m);
}

// Kinetic: lap(r^(n-1) e^(-zeta r) Y) = [b0 r^(n-3) + b1 r^(n-2) + b2 r^(n-1)] e^(-zeta r) Y.
void local_overlap_kinetic(int na, int la, double za, int nb, int lb, double zb, int m, double R,
                           double& s_out, double& t_out) {
    s_out = local_integral(na, la, za, nb, lb, zb, m, R);
    const double pb = nb - 1.0;
    const double b0 = pb * (pb + 1.0) - lb * (lb + 1.0), b1 = -2.0 * zb * (pb + 1.0), b2 = zb * zb;
    double t = b1 * local_integral(na, la, za, nb - 1, lb, zb, m, R) + b2 * s_out;
    if (b0 != 0.0) t += b0 * local_integral(na, la, za, nb - 2, lb, zb, m, R);
    t_out = -0.5 * t;
}

struct PairFrame {
    double R = 0.0;
    double q[3][3]{}; // rows: pair-frame x, y, z axes in molecular coordinates
};

PairFrame pair_frame(const double ra[3], const double rb[3]) {
    PairFrame f;
    double ez[3] = {rb[0] - ra[0], rb[1] - ra[1], rb[2] - ra[2]};
    f.R = std::sqrt(ez[0] * ez[0] + ez[1] * ez[1] + ez[2] * ez[2]);
    for (double& v : ez) v /= f.R;
    const double tmp[3] = {std::abs(ez[0]) < 0.9 ? 1.0 : 0.0, std::abs(ez[0]) < 0.9 ? 0.0 : 1.0, 0.0};
    double ex[3] = {ez[1] * tmp[2] - ez[2] * tmp[1], ez[2] * tmp[0] - ez[0] * tmp[2], ez[0] * tmp[1] - ez[1] * tmp[0]};
    const double nx = std::sqrt(ex[0] * ex[0] + ex[1] * ex[1] + ex[2] * ex[2]);
    for (double& v : ex) v /= nx;
    const double ey[3] = {ez[1] * ex[2] - ez[2] * ex[1], ez[2] * ex[0] - ez[0] * ex[2], ez[0] * ex[1] - ez[1] * ex[0]};
    for (int k = 0; k < 3; ++k) {
        f.q[0][k] = ex[k];
        f.q[1][k] = ey[k];
        f.q[2][k] = ez[k];
    }
    return f;
}

void angles(const double v[3], double& theta, double& phi) {
    theta = std::acos(std::max(-1.0, std::min(1.0, v[2])));
    phi = std::atan2(v[1], v[0]);
    if (phi < 0.0) phi += 2.0 * std::numbers::pi;
}

// C[(m + l) * (2l + 1) + (m' + l)] with Y_lm(u) = sum_m' C[m, m'] Y_lm'(Q u): exact projection
// on the pair-frame harmonics (Gauss-Legendre x trapezoid, exact for the degree-2l products).
std::vector<double> rotation(int l, const PairFrame& f) {
    const int d = 2 * l + 1;
    std::vector<double> c(static_cast<size_t>(d) * d, 0.0);
    auto [x, w] = gauss_legendre(l + 2);
    const int n_phi = 2 * l + 3;
    std::vector<double> ym(d), yp(d);
    for (size_t i = 0; i < x.size(); ++i) {
        const double st = std::sqrt(std::max(0.0, 1.0 - x[i] * x[i]));
        for (int k = 0; k < n_phi; ++k) {
            const double ph = 2.0 * std::numbers::pi * k / n_phi;
            const double v[3] = {st * std::cos(ph), st * std::sin(ph), x[i]};
            double u[3];
            for (int a = 0; a < 3; ++a) u[a] = f.q[0][a] * v[0] + f.q[1][a] * v[1] + f.q[2][a] * v[2];
            double tu, pu, tv, pv;
            angles(u, tu, pu);
            angles(v, tv, pv);
            for (int m = -l; m <= l; ++m) {
                ym[m + l] = real_spherical_harmonic(l, m, tu, pu);
                yp[m + l] = real_spherical_harmonic(l, m, tv, pv);
            }
            const double wt = w[i] * 2.0 * std::numbers::pi / n_phi;
            for (int a = 0; a < d; ++a)
                for (int b = 0; b < d; ++b) c[static_cast<size_t>(a) * d + b] += wt * ym[a] * yp[b];
        }
    }
    return c;
}

// Rotated, normalized element from the pair-frame integrals local[|m'|].
double rotate(const std::vector<double>& ca, int la, int ma, const std::vector<double>& cb, int lb, int mb,
              const double* local) {
    const int lmin = std::min(la, lb);
    double v = 0.0;
    for (int mp = -lmin; mp <= lmin; ++mp)
        v += ca[static_cast<size_t>(ma + la) * (2 * la + 1) + mp + la] * cb[static_cast<size_t>(mb + lb) * (2 * lb + 1) + mp + lb]
             * local[std::abs(mp)];
    return v;
}

} // namespace

void two_center_overlap_kinetic(int na, int la, int ma, double zeta_a, double norm_a, const double ra[3],
                                int nb, int lb, int mb, double zeta_b, double norm_b, const double rb[3],
                                double& overlap, double& kinetic) {
    const PairFrame f = pair_frame(ra, rb);
    const auto ca = rotation(la, f), cb = rotation(lb, f);
    std::vector<double> ls(std::min(la, lb) + 1), lt(std::min(la, lb) + 1);
    for (int m = 0; m <= std::min(la, lb); ++m) local_overlap_kinetic(na, la, zeta_a, nb, lb, zeta_b, m, f.R, ls[m], lt[m]);
    overlap = norm_a * norm_b * rotate(ca, la, ma, cb, lb, mb, ls.data());
    kinetic = norm_a * norm_b * rotate(ca, la, ma, cb, lb, mb, lt.data());
}

long apply_two_center_overlap_kinetic(std::vector<double>& S, std::vector<double>& T, const PlanData& data) {
    const int n = data.n_orbitals();
    const int nc = data.n_centers();

    // Shells per center: (n, l, zeta) -> orbital indices.
    struct Shell {
        int n, l;
        double zeta;
        std::vector<int> orbitals;
    };
    std::vector<std::vector<Shell>> shells(nc);
    {
        std::vector<std::map<std::tuple<int, int, double>, int>> index(nc);
        for (int orb = 0; orb < n; ++orb) {
            const int c = data.orbital_center_rows[orb];
            const auto key = std::make_tuple(data.orbital_n[orb], data.orbital_l[orb], data.orbital_alphas[orb]);
            auto [it, inserted] = index[c].try_emplace(key, static_cast<int>(shells[c].size()));
            if (inserted) shells[c].push_back({data.orbital_n[orb], data.orbital_l[orb], data.orbital_alphas[orb], {}});
            shells[c][it->second].orbitals.push_back(orb);
        }
    }

    std::vector<std::pair<int, int>> pairs;
    for (int a = 0; a < nc; ++a)
        for (int b = a + 1; b < nc; ++b) pairs.emplace_back(a, b);

    long written = 0;
#ifdef STO_CORE_HAVE_OPENMP
#pragma omp parallel for schedule(dynamic) reduction(+ : written)
#endif
    for (size_t pi = 0; pi < pairs.size(); ++pi) {
        const auto [a, b] = pairs[pi];
        const PairFrame f = pair_frame(&data.center_coordinates[3 * a], &data.center_coordinates[3 * b]);
        std::map<int, std::vector<double>> rot;
        auto rot_for = [&](int l) -> const std::vector<double>& {
            auto it = rot.find(l);
            if (it == rot.end()) it = rot.emplace(l, rotation(l, f)).first;
            return it->second;
        };
        double ls[8], lt[8];
        for (const Shell& sa : shells[a]) {
            for (const Shell& sb : shells[b]) {
                const int lmin = std::min(sa.l, sb.l);
                for (int m = 0; m <= lmin; ++m)
                    local_overlap_kinetic(sa.n, sa.l, sa.zeta, sb.n, sb.l, sb.zeta, m, f.R, ls[m], lt[m]);
                const auto& ca = rot_for(sa.l);
                const auto& cb = rot_for(sb.l);
                for (int i : sa.orbitals) {
                    for (int j : sb.orbitals) {
                        const double nn = data.orbital_norms[i] * data.orbital_norms[j];
                        const double sv = nn * rotate(ca, sa.l, data.orbital_m[i], cb, sb.l, data.orbital_m[j], ls);
                        const double tv = nn * rotate(ca, sa.l, data.orbital_m[i], cb, sb.l, data.orbital_m[j], lt);
                        S[static_cast<size_t>(i) * n + j] = S[static_cast<size_t>(j) * n + i] = sv;
                        T[static_cast<size_t>(i) * n + j] = T[static_cast<size_t>(j) * n + i] = tv;
                        ++written;
                    }
                }
            }
        }
    }
    return written;
}

} // namespace sto_core

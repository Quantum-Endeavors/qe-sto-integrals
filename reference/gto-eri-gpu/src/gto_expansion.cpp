#include "gto_expansion.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace gto_eri {

    namespace {

        constexpr double kPi = 3.14159265358979323846264338327950288;

        double factorial(int n) { return std::tgamma(static_cast<double>(n) + 1.0); }

        double binomial(int n, int k) { return factorial(n) / (factorial(k) * factorial(n - k)); }

    } // namespace

    // ---- public -------------------------------------------------------------------------------

    void validate(const Sto& s) {
        if (s.n < 1) throw std::invalid_argument("n must be >= 1");
        if (s.l < 0 || s.l >= s.n) throw std::invalid_argument("l must satisfy 0 <= l < n");
        if (s.l > kMaxL) throw std::invalid_argument("l must be less than or equal to " + std::to_string(kMaxL));
        if (std::abs(s.m) > s.l) throw std::invalid_argument("m must satisfy |m| <= l");
        if (!(s.zeta > 0.0) || !std::isfinite(s.zeta)) throw std::invalid_argument("zeta must be greater than 0");
        for (double c : s.center)
            if (!std::isfinite(c)) throw std::invalid_argument("center must be finite");
    }

    std::vector<Monomial> real_solid_harmonic(int l, int m) {
        const int am = std::abs(m);
        // Re (m > 0) or Im (m < 0) of (x + i y)^|m|, as (power of x, power of y, coefficient).
        std::vector<std::array<double, 3>> xy;
        for (int j = 0; j <= am; ++j) {
            const bool real_term = j % 2 == 0;
            if (m > 0 && !real_term) continue;
            if (m < 0 && real_term) continue;
            const double sign = (j % 4 == 0 || j % 4 == 1) ? 1.0 : -1.0; // i^j = 1, i, -1, -i
            xy.push_back({static_cast<double>(am - j), static_cast<double>(j), sign * binomial(am, j)});
        }
        // r^(l-|m|) d^|m| P_l / dt^|m| (t = z / r)  =  sum_kk c_kk z^q (r^2)^kk,  q = l - |m| - 2 kk.
        const double norm = std::sqrt((2.0 * l + 1.0) / (4.0 * kPi) * factorial(l - am) / factorial(l + am)) *
                            (m == 0 ? 1.0 : std::sqrt(2.0));
        std::map<std::array<int, 3>, double> poly;
        for (int kk = 0; 2 * kk <= l; ++kk) {
            const int pw = l - 2 * kk;
            if (pw < am) continue;
            const double c = ((kk % 2) ? -1.0 : 1.0) * binomial(l, kk) * binomial(2 * l - 2 * kk, l) / std::ldexp(1.0, l) *
                             factorial(pw) / factorial(pw - am);
            const int q = pw - am;
            for (int a = 0; a <= kk; ++a)
                for (int b = 0; a + b <= kk; ++b) {
                    const int    cz = kk - a - b;
                    const double cc = factorial(kk) / (factorial(a) * factorial(b) * factorial(cz));
                    for (const auto& term : xy) {
                        const std::array<int, 3> key{static_cast<int>(term[0]) + 2 * a, static_cast<int>(term[1]) + 2 * b,
                                                     q + 2 * cz};
                        poly[key] += norm * c * cc * term[2];
                    }
                }
        }
        std::vector<Monomial> out;
        for (const auto& [key, c] : poly)
            if (std::abs(c) > 1e-14) out.push_back({key[0], key[1], key[2], c});
        return out;
    }

    RadialExpansion expand_radial(int k, double zeta, double h, double zeta_cusp) {
        // y = ln(s / zeta^2), t = zeta / (2 sqrt s) = e^(-y/2) / 2. Below y_lo the e^(-t^2) factor
        // is < 1e-20. Above y_hi the omitted weight only changes the function within
        // r < e^(-y_hi/2) / zeta of the nucleus. That is negligible (~e^(-2 y_hi) / 16 relative,
        // 3e-15 at y_hi = 15) only if every other function on the same centre is smooth on that
        // scale. A tight partner (zeta_cusp >> zeta) is not: with a fixed y_hi = 15 a (1s 1s | 1s 1s)
        // one-centre integral with exponents 7 and 0.625 came out 8.8e-13 low, with 40 and 0.52
        // 5.9e-12 low, and successive levels agreed on the wrong value. So the cut-off is placed
        // relative to the tightest function on the centre: s_max = zeta_cusp^2 e^15.
        const double y_lo = -std::log(4.0 * (50.0 + 2.0 * k));
        const double y_hi = 15.0 + 2.0 * std::log(std::max(1.0, zeta_cusp / zeta));
        const int    count = static_cast<int>(std::floor((y_hi - y_lo) / h)) + 1;
        RadialExpansion e;
        e.exponents.reserve(static_cast<size_t>(count));
        e.weights.reserve(static_cast<size_t>(count));
        for (int j = 0; j < count; ++j) {
            const double y = y_hi - j * h;
            const double s = zeta * zeta * std::exp(y);
            const double t = 0.5 * std::exp(-0.5 * y);
            // Physicists' Hermite H_(k+1)(t).
            double hm1 = 1.0, hm = 2.0 * t;
            for (int n = 1; n <= k; ++n) {
                const double next = 2.0 * t * hm - 2.0 * n * hm1;
                hm1 = hm;
                hm  = next;
            }
            // (-d/dzeta)^k of zeta/(2 sqrt pi) s^(-3/2) e^(-zeta^2/4s), times ds = s dy.
            const double w = h / std::sqrt(kPi) * std::sqrt(s) * std::pow(2.0 * std::sqrt(s), -(k + 1)) * hm * std::exp(-t * t);
            if (w == 0.0) continue;
            e.exponents.push_back(s);
            e.weights.push_back(w);
        }
        return e;
    }

    void boys(int nmax, double T, double* F) {
        const double e = std::exp(-T);
        if (T < 35.0) {
            // F_nmax by its series, then downward recursion (stable).
            double term = 1.0 / (2.0 * nmax + 1.0), sum = term;
            for (int i = 1; i < 1000; ++i) {
                term *= 2.0 * T / (2.0 * nmax + 2.0 * i + 1.0);
                sum += term;
                if (term < sum * 1e-17) break;
            }
            F[nmax] = e * sum;
            for (int n = nmax; n > 0; --n) F[n - 1] = (2.0 * T * F[n] + e) / (2.0 * n - 1.0);
        } else {
            // Upward recursion from F_0 (stable once e^-T is negligible next to F_n).
            F[0] = 0.5 * std::sqrt(kPi / T) * std::erf(std::sqrt(T));
            for (int n = 0; n < nmax; ++n) F[n + 1] = ((2.0 * n + 1.0) * F[n] - e) / (2.0 * T);
        }
    }

} // namespace gto_eri

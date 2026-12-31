#include "sto_dft/basis.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string>

namespace sto_dft {

    namespace {

        f64 log_factorial(int n) { return std::lgamma(n + 1.0); }

        /** Normalization of S_lm relative to Pi_l^|m| x Re/Im (x + iy)^|m|. */
        f64 angular_norm(int l, int m) {
            const int am = std::abs(m);
            const f64 k  = std::sqrt((2.0 * l + 1.0) / (4.0 * std::numbers::pi)
                                     * std::exp(log_factorial(l - am) - log_factorial(l + am)));
            return am == 0 ? k : std::numbers::sqrt2 * k;
        }

        f64 radial_norm(int n, f64 zeta) {
            return std::exp(0.5 * ((2.0 * n + 1.0) * std::log(2.0 * zeta) - log_factorial(2 * n)));
        }

        /** Upper bound of max(|phi|, |grad phi|) at distance r. */
        f64 envelope(const Basis& basis, int i, f64 r) {
            const i32* q = basis.quantum.data() + 3 * i;
            if (basis.slater) {
                const int n = q[0], l = q[1];
                const f64 zeta = basis.zeta[i];
                // |S_lm| <= sqrt((2l+1)/4pi); |grad| <= |f'| |S| + f |grad S|, |grad S| <= (l+1) |S|_max / r
                const f64 f = radial_norm(n, zeta) * std::sqrt((2.0 * l + 1.0) / (4.0 * std::numbers::pi))
                              * std::pow(r, n - 1) * std::exp(-zeta * r);
                return f * (1.0 + zeta + (n + l) / r);
            }
            const int power = q[0] + q[1] + q[2];
            f64       sum   = 0.0;
            for (int k = basis.primitive[i]; k < basis.primitive[i + 1]; ++k) {
                const f64 a = basis.exponent[k];
                sum += std::abs(basis.weight[k]) * std::pow(r, power) * std::exp(-a * r * r) * (1.0 + 2.0 * a * r + power / r);
            }
            return sum;
        }

    } // namespace

    SolidHarmonicTable make_solid_harmonic_table() {
        SolidHarmonicTable t{};
        for (int l = 0; l <= kMaxL; ++l)
            for (int m = 0; m <= l; ++m)
                for (int k = 0; 2 * k <= l - m; ++k) {
                    // a_k = (-1)^k 2^-l (2l-2k)! / (k! (l-k)! (l-m-2k)!)
                    const f64 a = std::round(std::exp(log_factorial(2 * l - 2 * k) - log_factorial(k) - log_factorial(l - k)
                                                      - log_factorial(l - m - 2 * k)))
                                  / std::ldexp(1.0, l);
                    t.a[l][m][k] = k % 2 == 1 ? -a : a;
                }
        return t;
    }

    BasisView Basis::view() const {
        BasisView v;
        v.n         = size();
        v.slater    = slater;
        v.centers   = centers.data();
        v.atom      = atom.data();
        v.quantum   = quantum.data();
        v.zeta      = zeta.data();
        v.norm      = norm.data();
        v.primitive = primitive.data();
        v.exponent  = exponent.data();
        v.weight    = weight.data();
        v.harmonics = make_solid_harmonic_table();
        return v;
    }

    namespace {
        void check_atoms(const Molecule& molecule, const vec<i32>& atom, const vec<i32>& triples) {
            if (atom.empty() || triples.size() != 3 * atom.size()) throw std::invalid_argument("malformed basis");
            for (const i32 a : atom)
                if (a < 0 || a >= molecule.atoms()) throw std::invalid_argument("a basis function names an atom that is not there");
        }
    } // namespace

    Basis make_slater_basis(const Molecule& molecule, vec<i32> atom, vec<i32> quantum, vec<f64> zeta) {
        check_atoms(molecule, atom, quantum);
        if (zeta.size() != atom.size()) throw std::invalid_argument("malformed basis");
        Basis b;
        b.centers = molecule.coordinates;
        b.norm.resize(atom.size());
        for (usize i = 0; i < atom.size(); ++i) {
            const int n = quantum[3 * i], l = quantum[3 * i + 1], m = quantum[3 * i + 2];
            if (l < 0 || l > kMaxL || n < l + 1 || std::abs(m) > l || !(zeta[i] > 0.0))
                throw std::invalid_argument("basis function " + std::to_string(i) + ": unsupported (n, l, m, zeta)");
            b.norm[i] = radial_norm(n, zeta[i]) * angular_norm(l, m);
        }
        b.atom    = std::move(atom);
        b.quantum = std::move(quantum);
        b.zeta    = std::move(zeta);
        return b;
    }

    Basis make_gaussian_basis(const Molecule& molecule, vec<i32> atom, vec<i32> powers, vec<i32> primitive,
                              vec<f64> exponent, vec<f64> weight) {
        check_atoms(molecule, atom, powers);
        if (primitive.size() != atom.size() + 1 || primitive.front() != 0 || !std::ranges::is_sorted(primitive)
            || static_cast<usize>(primitive.back()) != exponent.size() || weight.size() != exponent.size())
            throw std::invalid_argument("malformed Gaussian basis");
        Basis b;
        b.slater    = false;
        b.centers   = molecule.coordinates;
        b.atom      = std::move(atom);
        b.quantum   = std::move(powers);
        b.primitive = std::move(primitive);
        b.exponent  = std::move(exponent);
        b.weight    = std::move(weight);
        return b;
    }

    vec<f64> cutoff_radii(const Basis& basis, f64 eps) {
        vec<f64> radius(static_cast<usize>(basis.size()));
        for (int i = 0; i < basis.size(); ++i) {
            // start past the outermost radial peak, so a diffuse function that is still small near its
            // atom is not taken for a negligible one
            const i32* q    = basis.quantum.data() + 3 * i;
            f64        peak = 0.5;
            if (basis.slater) {
                peak = std::max(peak, (q[0] - 1.0) / basis.zeta[i]);
            } else {
                for (int k = basis.primitive[i]; k < basis.primitive[i + 1]; ++k)
                    peak = std::max(peak, std::sqrt((q[0] + q[1] + q[2]) / (2.0 * basis.exponent[k])));
            }
            f64 lo = peak, hi = peak;
            while (envelope(basis, i, hi) >= eps && hi < 1e4) {
                lo = hi;
                hi *= 1.5;
            }
            for (int it = 0; it < 60 && lo < hi; ++it) {
                const f64 mid                                  = 0.5 * (lo + hi);
                (envelope(basis, i, mid) >= eps ? lo : hi) = mid;
            }
            radius[i] = hi;
        }
        return radius;
    }

} // namespace sto_dft

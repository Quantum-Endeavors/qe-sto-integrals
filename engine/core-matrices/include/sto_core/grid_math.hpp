#pragma once

// What the grid pass computes at one point: the partition of space between the atoms, the value of
// an orbital, and a bound that tells which points can be left out. Compiled for the device
// (gpu_builder_cuda.cu) and for the host (tests/test_grid.cpp), so the tests check the GPU's numerics.

#include <cmath>
#include <vector>

#include "sto_core/plan.hpp"

#ifdef __CUDACC__
#define STO_CORE_HD __host__ __device__ inline
#else
#define STO_CORE_HD inline
#endif

namespace sto_core {

// The share of atom i against atom j at mu = (r_i - r_j) / R_ij: 1 at i, 0 at j, 1/2 midway. All its
// derivatives vanish at both nuclei, so a neighbour's tight core never reaches an atom's grid, where
// nothing could resolve it. (Becke's polynomial leaves about 1e-9 Eh there for an exponent of 32.)
// The constant balances that against the smoothness the angular rule needs.
STO_CORE_HD double partition_step(double mu) {
    const double left = 1.0 - mu * mu;
    if (left <= 0.0) return mu < 0.0 ? 1.0 : 0.0;
    return 0.5 * erfc(2.25 * mu / left);
}

// Unnormalized share of atom i: the product over all others. `distance[c * stride]` is the distance
// of the point to atom c. Shares below 1e-40 count as zero.
STO_CORE_HD double partition_cell(int i, int n_centers, const double* separations, const double* distance, long stride) {
    double product = 1.0;
    for (int j = 0; j < n_centers && product > 1e-40; ++j) {
        if (j != i) product *= partition_step((distance[i * stride] - distance[j * stride]) / separations[i * n_centers + j]);
    }
    return product > 1e-40 ? product : 0.0;
}

// The normalized share of atom `home`.
STO_CORE_HD double partition_weight(int home, int n_centers, const double* separations, const double* distance, long stride) {
    const double own = partition_cell(home, n_centers, separations, distance, stride);
    if (own == 0.0) return 0.0;
    double total = own;
    for (int i = 0; i < n_centers; ++i) {
        if (i != home) total += partition_cell(i, n_centers, separations, distance, stride);
    }
    return own / total;
}

// One normalized real STO.
struct OrbitalParams {
    double cx, cy, cz; // center
    double alpha;
    double norm;     // radial normalization (PlanData::orbital_norms)
    double ylm_coef; // sqrt((2l+1)/4pi (l-|m|)!/(l+|m|)!) * (m == 0 ? 1 : sqrt2 (-1)^|m|)
    int n, l, abs_m, m_sign; // m_sign: +1 cos(|m| phi), -1 sin(|m| phi), 0 for m == 0
};

std::vector<OrbitalParams> orbital_params(const PlanData& data);

// Associated Legendre P_l^m(x), m >= 0, with the Condon-Shortley phase.
STO_CORE_HD double associated_legendre(int l, int m, double x) {
    double p_mm = 1.0;
    if (m > 0) {
        const double somx2 = sqrt((1.0 - x) * (1.0 + x));
        double fact = 1.0;
        for (int i = 1; i <= m; ++i) {
            p_mm *= -fact * somx2;
            fact += 2.0;
        }
    }
    if (l == m) return p_mm;
    double p_prev = p_mm;
    double p_curr = x * (2.0 * m + 1.0) * p_mm;
    for (int ll = m + 2; ll <= l; ++ll) {
        const double p_next = ((2.0 * ll - 1.0) * x * p_curr - (ll + m - 1.0) * p_prev) / (ll - m);
        p_prev = p_curr;
        p_curr = p_next;
    }
    return p_curr;
}

STO_CORE_HD double radial_value(double norm, int n, double alpha, double r) {
    double power = 1.0;
    for (int k = 1; k < n; ++k) power *= r;
    return norm * power * exp(-alpha * r);
}

STO_CORE_HD double orbital_value(const OrbitalParams& o, double x, double y, double z) {
    const double dx = x - o.cx, dy = y - o.cy, dz = z - o.cz;
    const double r = sqrt(dx * dx + dy * dy + dz * dz);
    // On the z axis phi = 0, at the nucleus theta = 0 too.
    double cos_theta = 1.0, c1 = 1.0, s1 = 0.0;
    if (r > 0.0) {
        cos_theta = fmax(-1.0, fmin(1.0, dz / r));
        const double rho = sqrt(dx * dx + dy * dy);
        if (rho > 0.0) {
            c1 = dx / rho;
            s1 = dy / rho;
        }
    }
    double angular = 1.0; // cos(|m| phi) or sin(|m| phi)
    if (o.m_sign != 0) {
        double cm = 1.0, sm = 0.0;
        for (int k = 0; k < o.abs_m; ++k) {
            const double cn = cm * c1 - sm * s1;
            sm = sm * c1 + cm * s1;
            cm = cn;
        }
        angular = o.m_sign > 0 ? cm : sm;
    }
    return radial_value(o.norm, o.n, o.alpha, r) * o.ylm_coef * associated_legendre(o.l, o.abs_m, cos_theta) * angular;
}

// lap(orbital) / orbital at distance r > 0 from its center. The orbital is an eigenfunction of the
// angular part, so the ratio depends on r alone.
STO_CORE_HD double laplacian_ratio(int n, int l, double alpha, double r) {
    return (static_cast<double>(n * (n - 1) - l * (l + 1)) / r - 2.0 * alpha * n) / r + alpha * alpha;
}

STO_CORE_HD double orbital_laplacian(const OrbitalParams& o, double value, double x, double y, double z) {
    const double dx = x - o.cx, dy = y - o.cy, dz = z - o.cz;
    const double r = sqrt(dx * dx + dy * dy + dz * dz);
    return r > 0.0 ? value * laplacian_ratio(o.n, o.l, o.alpha, r) : 0.0; // another atom's nucleus has no weight
}

// A shell's radial function with its angular part replaced by the maximum sqrt((2l+1)/4pi).
struct ShellBound {
    int center, n, l;
    double alpha, norm;
};

std::vector<ShellBound> shell_bounds(const PlanData& data);

// A bound on |orbital| over all orbitals at a point.
STO_CORE_HD double largest_orbital(const ShellBound* shells, int n_shells, const double* distance, long stride) {
    double largest = 0.0;
    for (int s = 0; s < n_shells; ++s) {
        largest = fmax(largest, radial_value(shells[s].norm, shells[s].n, shells[s].alpha, distance[shells[s].center * stride]));
    }
    return largest;
}

// The same for |lap(orbital)|.
STO_CORE_HD double largest_laplacian(const ShellBound* shells, int n_shells, const double* distance, long stride) {
    double largest = 0.0;
    for (int s = 0; s < n_shells; ++s) {
        const double r = distance[shells[s].center * stride];
        if (r > 0.0) {
            largest = fmax(largest, radial_value(shells[s].norm, shells[s].n, shells[s].alpha, r)
                                        * fabs(laplacian_ratio(shells[s].n, shells[s].l, shells[s].alpha, r)));
        }
    }
    return largest;
}

// W enters the X2C Hamiltonian divided by 4 c^2; its errors count on that scale.
constexpr double kPvpScale = 1.0 / (4.0 * 137.03599967994 * 137.03599967994);

struct GridPoint {
    double x, y, z;
    double w;  // quadrature weight times the atom's share
    double wv; // w times the potential of the nuclei
};

struct GridInput {
    const double* centers; // (n_centers, 3)
    const int* elements;
    const double* separations; // (n_centers, n_centers)
    int n_centers;
    const ShellBound* shells;
    int n_shells;
    double tolerance; // points that change no matrix entry by more than this are left out
    bool x2c;         // W / (4 c^2) counts as a matrix too
};

// The point `home + r * direction` with quadrature weight `weight`. False when it is negligible.
// `distance` is scratch for n_centers values, `stride` apart.
STO_CORE_HD bool grid_point(const GridInput& in, int home, double r, const double* direction, double weight, double* distance,
                            long stride, GridPoint& out) {
    out.x = in.centers[3 * home] + r * direction[0];
    out.y = in.centers[3 * home + 1] + r * direction[1];
    out.z = in.centers[3 * home + 2] + r * direction[2];
    double potential = 0.0;
    for (int c = 0; c < in.n_centers; ++c) {
        const double dx = out.x - in.centers[3 * c], dy = out.y - in.centers[3 * c + 1], dz = out.z - in.centers[3 * c + 2];
        const double d = sqrt(dx * dx + dy * dy + dz * dz);
        distance[c * stride] = d;
        if (d > 0.0) potential -= in.elements[c] / d;
    }
    const double largest = largest_orbital(in.shells, in.n_shells, distance, stride);
    const double position = 1.0 + sqrt(out.x * out.x + out.y * out.y + out.z * out.z);
    double bound = largest * largest * fmax(-potential, position); // of every integrand here
    if (in.x2c) bound = fmax(bound, kPvpScale * largest * largest_laplacian(in.shells, in.n_shells, distance, stride) * -potential);
    if (weight * bound <= in.tolerance) return false;
    out.w = weight * partition_weight(home, in.n_centers, in.separations, distance, stride);
    out.wv = out.w * potential;
    return out.w * bound > in.tolerance;
}

} // namespace sto_core

#include "sto_dft/forces.hpp"

#include "sto_core/plan.hpp"
#include "sto_core/two_center.hpp"
#include "sto_dft/grid_math.hpp"
#include "sto_dft/spin_density.hpp"

#include <cblas.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>

namespace sto_dft {

    vec<f64> nuclear_potential(const Molecule& molecule, const Grid& grid) {
        vec<f64> out(grid.size());
#pragma omp parallel for schedule(static)
        for (i64 p = 0; p < static_cast<i64>(grid.size()); ++p) {
            const f64* r   = grid.points.data() + 3 * p;
            f64        sum = 0.0;
            for (int a = 0; a < molecule.atoms(); ++a) {
                const f64* c = molecule.coordinates.data() + 3 * a;
                sum -= molecule.elements[static_cast<usize>(a)] / std::hypot(r[0] - c[0], r[1] - c[1], r[2] - c[2]);
            }
            out[static_cast<usize>(p)] = sum;
        }
        return out;
    }

    // int rho dV_A/dR_A = int grad rho V_A
    void add_nuclear_field_gradient(const Molecule& molecule, const Grid& grid, std::span<const f64> density_gradient,
                                    std::span<f64> gradient) {
#pragma omp parallel for schedule(static)
        for (int a = 0; a < molecule.atoms(); ++a) {
            const f64* c      = molecule.coordinates.data() + 3 * a;
            f64        sum[3] = {};
            for (usize p = 0; p < grid.size(); ++p) {
                const f64* r = grid.points.data() + 3 * p;
                const f64  v = -grid.weights[p] / std::hypot(r[0] - c[0], r[1] - c[1], r[2] - c[2]);
                for (usize d = 0; d < 3; ++d) sum[d] += v * density_gradient[3 * p + d];
            }
            for (usize d = 0; d < 3; ++d) gradient[3 * static_cast<usize>(a) + d] += molecule.elements[static_cast<usize>(a)] * sum[d];
        }
    }

    vec<f64> nuclear_operator_gradient(const Molecule& molecule, const Grid& grid, std::span<const f64> nuclei, std::span<const f64> p,
                                       std::span<const f64> q, const FunctionSum& add) {
        const usize size = grid.size();
        GridChannel of_density{{nuclei.begin(), nuclei.end()}, vec<f64>(3 * size, 0.0), {}};
        GridChannel of_tau{vec<f64>(size, 0.0), of_density.flux, of_density.vrho};
        for (f64& v : of_tau.vtau) v *= 2.0;
        vec<f64> gradient(3 * static_cast<usize>(molecule.atoms()), 0.0), of_point(3 * size, 0.0);
        add(of_density, p, gradient, of_point);
        add(of_tau, q, gradient, of_point);
        for (usize i = 0; i < size; ++i) {
            const f64 factor = -grid.weights[i] * nuclei[i];
            for (usize d = 0; d < 3; ++d) of_point[3 * i + d] = factor != 0.0 ? of_point[3 * i + d] / factor : 0.0;
        }
        add_nuclear_field_gradient(molecule, grid, of_point, gradient);
        return gradient;
    }

    void add_weight_gradient_host(const Molecule& molecule, const Grid& grid, std::span<const f64> energy_density,
                                  std::span<f64> gradient) {
        const int atoms = molecule.atoms();
        if (atoms == 1) return;
        const BeckeTables tables = becke_tables(molecule);
#pragma omp parallel
        {
            vec<f64> scratch(2 * static_cast<usize>(atoms)), mine(gradient.size(), 0.0);
#pragma omp for schedule(static)
            for (i64 pp = 0; pp < static_cast<i64>(grid.size()); ++pp) {
                const usize p = static_cast<usize>(pp);
                const f64*  r = grid.points.data() + 3 * p;
                add_becke_weight_gradient(atoms, molecule.coordinates.data(), tables.inverse_distance.data(), tables.adjust.data(),
                                          grid.origin.atom(p), r[0], r[1], r[2], energy_density[p] * grid.origin.product_weight(p),
                                          scratch.data(), mine.data());
            }
#pragma omp critical(sto_dft_weight_gradient)
            std::ranges::transform(gradient, mine, gradient.begin(), std::plus{});
        }
    }

    vec<f64> overlap_kinetic_gradient(const Molecule& molecule, const Basis& basis, std::span<const f64> density,
                                      std::span<const f64> energy_weighted) {
        if (!basis.slater) throw std::invalid_argument("overlap_kinetic_gradient() needs Slater functions");
        // central differences of order 8; at this step both the truncation and the rounding are about 1e-10
        constexpr f64 kStep           = 0.05;
        constexpr f64 kCoefficients[] = {4.0 / 5.0, -1.0 / 5.0, 4.0 / 105.0, -1.0 / 280.0};
        const usize   n = static_cast<usize>(basis.size()), atoms = static_cast<usize>(molecule.atoms());
        vec<vec<usize>> functions(atoms);
        for (usize i = 0; i < n; ++i) functions[static_cast<usize>(basis.atom[i])].push_back(i);

        vec<f64> gradient(3 * atoms, 0.0);
        // S and T of two atoms depend only on where one is as seen from the other
#pragma omp parallel for collapse(2) schedule(dynamic)
        for (usize a = 0; a < atoms; ++a)
            for (usize b = 0; b < atoms; ++b) {
                if (b >= a) continue;
                sto_core::PlanData pair;
                pair.center_ids = {0, 1};
                pair.center_coordinates.assign(6, 0.0);
                vec<usize> index;
                for (const usize atom : {a, b})
                    for (const usize i : functions[atom]) {
                        index.push_back(i);
                        pair.orbital_center_rows.push_back(atom == a ? 0 : 1);
                        pair.orbital_n.push_back(basis.quantum[3 * i]);
                        pair.orbital_l.push_back(basis.quantum[3 * i + 1]);
                        pair.orbital_m.push_back(basis.quantum[3 * i + 2]);
                        pair.orbital_alphas.push_back(basis.zeta[i]);
                        const f64 nn = basis.quantum[3 * i], z = basis.zeta[i];
                        pair.orbital_norms.push_back(std::pow(2.0 * z, nn + 0.5) / std::sqrt(std::tgamma(2.0 * nn + 1.0)));
                    }
                const usize k = index.size(), ka = functions[a].size();
                vec<f64>    s(k * k), t(k * k);
                for (usize d = 0; d < 3; ++d) {
                    f64 slope = 0.0;
                    for (int step = 1; step <= 4; ++step)
                        for (const f64 sign : {1.0, -1.0}) {
                            for (usize e = 0; e < 3; ++e)
                                pair.center_coordinates[e] = molecule.coordinates[3 * a + e] - molecule.coordinates[3 * b + e];
                            pair.center_coordinates[d] += sign * step * kStep;
                            sto_core::apply_two_center_overlap_kinetic(s, t, pair);
                            f64 sum = 0.0;
                            for (usize i = 0; i < ka; ++i)
                                for (usize j = ka; j < k; ++j) {
                                    const usize at = index[i] * n + index[j];
                                    sum += density[at] * t[i * k + j] - energy_weighted[at] * s[i * k + j];
                                }
                            slope += sign * kCoefficients[step - 1] / kStep * sum;
                        }
#pragma omp critical(sto_dft_overlap_gradient)
                    {
                        gradient[3 * a + d] += 2.0 * slope;
                        gradient[3 * b + d] -= 2.0 * slope;
                    }
                }
            }
        return gradient;
    }

    NuclearRepulsion nuclear_repulsion(const Molecule& molecule) {
        const usize      atoms = static_cast<usize>(molecule.atoms());
        NuclearRepulsion out;
        out.gradient.assign(3 * atoms, 0.0);
        for (usize a = 0; a < atoms; ++a)
            for (usize b = 0; b < a; ++b) {
                f64 r[3], square = 0.0;
                for (usize d = 0; d < 3; ++d) {
                    r[d] = molecule.coordinates[3 * a + d] - molecule.coordinates[3 * b + d];
                    square += r[d] * r[d];
                }
                const f64 e = static_cast<f64>(molecule.elements[a]) * molecule.elements[b] / std::sqrt(square);
                out.energy += e;
                for (usize d = 0; d < 3; ++d) {
                    out.gradient[3 * a + d] -= e * r[d] / square;
                    out.gradient[3 * b + d] += e * r[d] / square;
                }
            }
        return out;
    }

    vec<f64> energy_weighted_density(std::span<const f64> density, std::span<const f64> fock, usize spins) {
        const usize one = density.size() / spins;
        const int   n   = static_cast<int>(std::lround(std::sqrt(static_cast<f64>(one))));
        if (fock.size() != density.size()) throw std::invalid_argument("the Kohn-Sham matrix has the wrong size");
        vec<f64> half(one), out(one, 0.0);
        for (usize s = 0; s < spins; ++s) {
            const f64* d = of_spin(density, spins, s).data();
            const f64* f = of_spin(fock, spins, s).data();
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, spins == 1 ? 0.5 : 1.0, d, n, f, n, 0.0, half.data(), n);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0, half.data(), n, d, n, 1.0, out.data(), n);
        }
        return out;
    }

} // namespace sto_dft

// The Coulomb potential on the grid cuts the density with a partition of its own. A point that build_grid() drops must
// carry no charge in that one either: in caffeine 1e-6 electrons were missing on the finest grid, and 6e-5 Eh.

#include "sto_dft/coulomb_grid.hpp"

#include <cmath>
#include <cstdio>

using namespace sto_dft;

namespace {

    struct Atom {
        i32 element;
        f64 x, y, z;
    };
    constexpr Atom kCaffeine[] = {
        {6, 2.1185, -4.0362, 6.4911}, {7, 1.1263, -3.5797, 3.9970}, {6, -0.0981, -5.3005, 2.4999},
        {7, -0.7767, -4.3033, 0.3199}, {6, 0.0482, -1.8681, 0.4452}, {6, 1.2241, -1.3642, 2.6781},
        {6, 2.2590, 1.0378, 3.2876}, {8, 3.3155, 1.4724, 5.3062}, {7, 1.9374, 2.8098, 1.3548},
        {6, 0.7323, 2.3614, -0.9808}, {8, 0.5403, 4.0547, -2.5746}, {7, -0.2218, -0.0608, -1.3988},
        {6, -1.4882, -0.6775, -3.7523}, {6, 2.9135, 5.3395, 1.7467}, {1, 1.7475, -5.9948, 7.0322},
        {1, 4.1553, -3.6966, 6.4612}, {1, 1.1812, -2.7590, 7.8159}, {1, -0.4432, -7.2324, 3.0797},
        {1, -3.4230, -1.2819, -3.3399}, {1, -0.4659, -2.2140, -4.6867}, {1, -1.5623, 0.9402, -5.0348},
        {1, 1.3542, 6.6918, 1.5993}, {1, 4.2902, 5.7662, 0.2620}, {1, 3.8227, 5.5649, 3.5870}};

    /** Charge of spherical atoms (slowest decay as in a valence shell) that the grid gives to the atoms' pieces. */
    f64 charge(const Molecule& molecule, const Grid& grid) {
        const vec<f64> share = density_partition(molecule, grid, becke_weights_host);
        f64            sum   = 0.0;
#pragma omp parallel for reduction(+ : sum)
        for (i64 pp = 0; pp < static_cast<i64>(grid.size()); ++pp) {
            const usize p       = static_cast<usize>(pp);
            const f64*  r       = grid.points.data() + 3 * p;
            f64         density = 0.0;
            for (const Atom& a : kCaffeine) density += a.element * std::exp(-2.4 * std::hypot(r[0] - a.x, r[1] - a.y, r[2] - a.z));
            sum += grid.origin.product_weight(p) * share[p] * density;
        }
        return sum;
    }

} // namespace

int main() {
    Molecule molecule;
    for (const Atom& a : kCaffeine) {
        molecule.elements.push_back(a.element);
        molecule.coordinates.insert(molecule.coordinates.end(), {a.x, a.y, a.z});
    }
    const Grid grid = build_grid(molecule, grid_preset("small"));

    Grid whole; // every point of every shell
    whole.origin = grid.origin;
    whole.origin.shell.clear();
    whole.origin.direction.clear();
    for (usize s = 0; s < grid.origin.shells.size(); ++s) {
        const GridShell& shell  = grid.origin.shells[s];
        const vec<f64>&  points = grid.origin.rules[static_cast<usize>(shell.rule)].points;
        for (usize k = 0; k < points.size() / 3; ++k) {
            for (usize d = 0; d < 3; ++d)
                whole.points.push_back(molecule.coordinates[3 * static_cast<usize>(shell.atom) + d] + shell.radius * points[3 * k + d]);
            whole.weights.push_back(0.0);
            whole.origin.shell.push_back(static_cast<i32>(s));
            whole.origin.direction.push_back(static_cast<i32>(k));
        }
    }
    const f64  missing = charge(molecule, whole) - charge(molecule, grid);
    const bool ok      = std::abs(missing) < 1e-11 && grid.size() < whole.size();
    std::printf("%s  %zu of %zu points kept, %.1e electrons on the others\n", ok ? "ok  " : "FAIL", grid.size(), whole.size(), missing);
    return ok ? 0 : 1;
}

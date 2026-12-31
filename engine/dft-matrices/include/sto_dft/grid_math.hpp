#pragma once

/* Becke's partition weight of one grid point, host and device. */

#include "sto_dft/hd.hpp"
#include "types.hpp"

#include <cmath>

namespace sto_dft {

    /** Becke's step s(mu) = (1 - p(p(p(mu)))) / 2, p(t) = 1.5 t - 0.5 t^3; `steps`: how often p is applied. */
    STO_DFT_HD f64 becke_step(f64 mu, int steps = 3) {
        for (int k = 0; k < steps; ++k) mu = 1.5 * mu - 0.5 * mu * mu * mu;
        return 0.5 * (1.0 - mu);
    }

    /**
     * Share of `owner`'s cell at point (x, y, z). `inverse_distance` and `adjust` are atoms x atoms
     * (1/R_AB and Becke's size adjustment a_AB); `distance` is scratch of one value per atom.
     */
    STO_DFT_HD f64 becke_weight(int atoms, const f64* centers, const f64* inverse_distance, const f64* adjust, int owner,
                                f64 x, f64 y, f64 z, f64* distance, int steps = 3) {
        if (atoms == 1) return 1.0;
        for (int b = 0; b < atoms; ++b) {
            const f64 dx = x - centers[3 * b], dy = y - centers[3 * b + 1], dz = z - centers[3 * b + 2];
            distance[b] = sqrt(dx * dx + dy * dy + dz * dz);
        }
        f64 sum = 0.0, own = 0.0;
        for (int b = 0; b < atoms; ++b) {
            f64 cell = 1.0;
            for (int c = 0; c < atoms && cell > 0.0; ++c) {
                if (c == b) continue;
                f64 mu = (distance[b] - distance[c]) * inverse_distance[b * atoms + c];
                mu += adjust[b * atoms + c] * (1.0 - mu * mu);
                cell *= becke_step(mu, steps);
            }
            sum += cell;
            if (b == owner) own = cell;
        }
        return sum > 0.0 ? own / sum : 0.0;
    }

    /**
     * Adds `factor` times the derivative of becke_weight() with respect to every atom's position to
     * `gradient` (atoms x 3). The point moves with its owner. `scratch`: two values per atom.
     */
    STO_DFT_HD void add_becke_weight_gradient(int atoms, const f64* centers, const f64* inverse_distance, const f64* adjust,
                                              int owner, f64 x, f64 y, f64 z, f64 factor, f64* scratch, f64* gradient) {
        if (atoms == 1) return;
        f64 *distance = scratch, *cell = scratch + atoms;
        for (int b = 0; b < atoms; ++b) {
            const f64 dx = x - centers[3 * b], dy = y - centers[3 * b + 1], dz = z - centers[3 * b + 2];
            distance[b] = sqrt(dx * dx + dy * dy + dz * dz);
        }
        const auto coordinate = [&](int b, int c) { return (distance[b] - distance[c]) * inverse_distance[b * atoms + c]; };
        f64        sum        = 0.0;
        for (int b = 0; b < atoms; ++b) {
            cell[b] = 1.0;
            for (int c = 0; c < atoms && cell[b] > 0.0; ++c) {
                if (c == b) continue;
                const f64 mu = coordinate(b, c);
                cell[b] *= becke_step(mu + adjust[b * atoms + c] * (1.0 - mu * mu));
            }
            sum += cell[b];
        }
        if (!(sum > 0.0)) return;
        const f64 share = cell[owner] / sum;
        for (int b = 0; b < atoms; ++b) {
            const f64 outer = factor * ((b == owner ? 1.0 : 0.0) - share) / sum * cell[b]; // d share / d cell_b x cell_b
            if (outer == 0.0) continue;
            for (int c = 0; c < atoms; ++c) {
                if (c == b) continue;
                const f64 mu = coordinate(b, c), a = adjust[b * atoms + c], inverse = inverse_distance[b * atoms + c];
                f64       t = mu + a * (1.0 - mu * mu), slope = -0.5; // of the step
                for (int k = 0; k < 3; ++k) {
                    slope *= 1.5 * (1.0 - t * t);
                    t = 1.5 * t - 0.5 * t * t * t;
                }
                const f64 step = 0.5 * (1.0 - t);
                if (!(step > 0.0) || slope == 0.0) continue;
                const f64 g = outer * slope / step * (1.0 - 2.0 * a * mu) * inverse;
                const f64 r[3] = {x, y, z};
                for (int d = 0; d < 3; ++d) {
                    const f64 to_b = distance[b] > 0.0 ? (r[d] - centers[3 * b + d]) / distance[b] : 0.0;
                    const f64 to_c = distance[c] > 0.0 ? (r[d] - centers[3 * c + d]) / distance[c] : 0.0;
                    const f64 axis = mu * (centers[3 * b + d] - centers[3 * c + d]) * inverse;
                    gradient[3 * b + d] -= g * (to_b + axis);
                    gradient[3 * c + d] += g * (to_c + axis);
                    gradient[3 * owner + d] += g * (to_b - to_c);
                }
            }
        }
    }

} // namespace sto_dft

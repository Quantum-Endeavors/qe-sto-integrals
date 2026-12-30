#include "sto_core/angular.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string>

namespace sto_core {

    namespace {

        struct LebedevRule {
            int points, degree, first, orbits;
        };

        /**
         * The points of an orbit are all sign changes and permutations of one: (0, 0, 1) for kind 0,
         * (0, s, s) for 1, (s, s, s) for 2, (a, a, c) for 3, (a, c, 0) for 4 and (a, b, c) for 5, where
         * s or c makes the length 1.
         */
        struct LebedevOrbit {
            int kind;
            double a, b, weight;
        };

#include "lebedev_tables.inc"

        std::array<double, 3> representative(const LebedevOrbit& o) {
            switch (o.kind) {
                case 0: return {0.0, 0.0, 1.0};
                case 1: return {0.0, std::sqrt(0.5), std::sqrt(0.5)};
                case 2: return {std::sqrt(1.0 / 3.0), std::sqrt(1.0 / 3.0), std::sqrt(1.0 / 3.0)};
                case 3: return {o.a, o.a, std::sqrt(1.0 - 2.0 * o.a * o.a)};
                case 4: return {o.a, std::sqrt(1.0 - o.a * o.a), 0.0};
                default: return {o.a, o.b, std::sqrt(1.0 - o.a * o.a - o.b * o.b)};
            }
        }

    } // namespace

    AngularRule lebedev_rule(int points) {
        const auto rule = std::ranges::find(kRules, points, &LebedevRule::points);
        if (rule == std::end(kRules)) throw std::invalid_argument("no Lebedev rule with " + std::to_string(points) + " points");
        AngularRule out;
        out.degree = rule->degree;
        for (int i = rule->first; i < rule->first + rule->orbits; ++i) {
            std::array<double, 3> p = representative(kOrbits[i]);
            std::ranges::sort(p);
            do {
                for (int signs = 0; signs < 8; ++signs) {
                    std::array<double, 3> q         = p;
                    bool               duplicate = false;
                    for (int d = 0; d < 3; ++d) {
                        if ((signs >> d & 1) == 0) continue;
                        duplicate = duplicate || p[d] == 0.0;
                        q[d]      = -q[d];
                    }
                    if (duplicate) continue;
                    out.points.insert(out.points.end(), q.begin(), q.end());
                    out.weights.push_back(4.0 * std::numbers::pi * kOrbits[i].weight);
                }
            } while (std::ranges::next_permutation(p).found);
        }
        return out;
    }

    int lebedev_points(int degree) {
        const auto rule = std::ranges::find_if(kRules, [&](const LebedevRule& r) { return r.degree >= degree; });
        if (rule == std::end(kRules)) throw std::invalid_argument("no Lebedev rule of degree " + std::to_string(degree));
        return rule->points;
    }

} // namespace sto_core

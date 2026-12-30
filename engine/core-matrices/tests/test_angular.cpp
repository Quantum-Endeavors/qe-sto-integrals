/* Every tabulated Lebedev rule: its number of points, unit vectors, and that it integrates products of
 * spherical harmonics as the degree promises, by the addition theorem: for any point q of the rule,
 * sum_p w_p P_l(p.q) = 0 for 1 <= l <= degree. */

#include "sto_core/angular.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <utility>
#include <vector>

int main() {
    using namespace sto_core;
    int failures = 0, rules = 0, previous = 0;
    for (int degree = 1; degree <= 101; ++degree) {
        const int points = lebedev_points(degree);
        if (points == previous) continue;
        previous               = points;
        const AngularRule rule = lebedev_rule(points);
        ++rules;
        double sum = 0.0, length = 0.0, worst = 0.0;
        for (std::size_t p = 0; p < rule.size(); ++p) {
            const double* r = &rule.points[3 * p];
            sum += rule.weights[p];
            length = std::max(length, std::abs(r[0] * r[0] + r[1] * r[1] + r[2] * r[2] - 1.0));
        }
        const double axis[3] = {0.36, 0.48, 0.8}; // no symmetry axis of the rules
        std::vector<double>  moment(static_cast<std::size_t>(rule.degree) + 1, 0.0);
        for (std::size_t p = 0; p < rule.size(); ++p) {
            const double* r  = &rule.points[3 * p];
            const double  x  = r[0] * axis[0] + r[1] * axis[1] + r[2] * axis[2];
            double        p0 = 1.0, p1 = x;
            for (int l = 1; l <= rule.degree; ++l) {
                moment[l] += rule.weights[p] * p1;
                p0 = std::exchange(p1, ((2 * l + 1) * x * p1 - l * p0) / (l + 1));
            }
        }
        for (int l = 1; l <= rule.degree; ++l) worst = std::max(worst, std::abs(moment[l]));
        const bool ok = rule.size() == static_cast<std::size_t>(points) && rule.degree >= degree && length < 1e-14
                        && std::abs(sum - 4.0 * std::numbers::pi) < 1e-12 && worst < 1e-12;
        std::printf("%s %4d points, degree %3d: weights %.1e, harmonics %.1e\n", ok ? "ok  " : "FAIL", points, rule.degree,
                    std::abs(sum - 4.0 * std::numbers::pi), worst);
        failures += ok ? 0 : 1;
    }
    std::printf("%d rules\n", rules);
    return failures == 0 && rules == 19 ? 0 : 1;
}

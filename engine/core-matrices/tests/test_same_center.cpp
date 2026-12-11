// Validates sto_core::same_center_overlap/kinetic against the Python
// implementation's own output (itself independently validated against
// scipy.integrate.quad -- see the Python package's tests/test_same_center.py).

#include "sto_core/same_center.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

namespace {

struct Case {
    int n1, l1, m1;
    double a1, norm1;
    int n2, l2, m2;
    double a2, norm2;
    double expected_s, expected_t;
};

std::vector<Case> cases = {
  {1,0,0,7.66,42.4007120694924, 2,0,0,2.25,8.768507213317447, 0.23128924909293208, -0.9330825079739795},
  {1,0,0,7.66,42.4007120694924, 1,0,0,7.66,42.4007120694924, 0.999999999999999, 29.337799999999973},
  {2,1,0,2.25,8.768507213317447, 2,1,0,2.25,8.768507213317447, 1.0000000000000013, 2.5312500000000036},
  {2,1,1,2.25,8.768507213317447, 2,1,1,2.25,8.768507213317447, 1.0000000000000013, 2.5312500000000036},
  {1,0,0,1.24,2.7616111239636907, 2,0,0,3.0,17.999999999999996, 0.922832439589378, 0.907821031905392},
  {3,2,1,1.5,1.7428425057933377, 4,2,1,1.9,2.0242582738125114, 0.995687984893708, 1.056140469690827},
  {3,2,1,1.5,1.7428425057933377, 3,2,-1,1.9,3.9863583804993943, 0.0, 0.0},
  {3,2,1,1.5,1.7428425057933377, 3,1,1,1.9,3.9863583804993943, 0.0, 0.0},
  {1,0,0,1.0,1.9999999999999998, 1,0,0,1.0,1.9999999999999998, 0.9999999999999998, 0.4999999999999999},
};

} // namespace

int main() {
    int failures = 0;
    for (const auto& c : cases) {
        double s = sto_core::same_center_overlap(c.n1, c.l1, c.m1, c.a1, c.norm1, c.n2, c.l2, c.m2, c.a2, c.norm2);
        double t = sto_core::same_center_kinetic(c.n1, c.l1, c.m1, c.a1, c.norm1, c.n2, c.l2, c.m2, c.a2, c.norm2);
        double s_err = std::abs(s - c.expected_s);
        double t_err = std::abs(t - c.expected_t);
        if (s_err > 1e-10 || t_err > 1e-9) {
            std::printf("FAIL (n1=%d,l1=%d,m1=%d)-(n2=%d,l2=%d,m2=%d): S got=%.15g exp=%.15g (err=%.2e), "
                        "T got=%.15g exp=%.15g (err=%.2e)\n",
                        c.n1, c.l1, c.m1, c.n2, c.l2, c.m2, s, c.expected_s, s_err, t, c.expected_t, t_err);
            ++failures;
        }
    }
    if (failures > 0) {
        std::printf("%d check(s) FAILED\n", failures);
        return 1;
    }
    std::printf("All same-center checks passed (%zu cases).\n", cases.size());
    return 0;
}

// Exact two-centre ERIs (src/fourier_sto/two_centre_eri.cpp) against gto-eri reference values.
//
// The references (tests/two_centre_refs.inc) are diatomics with made-up exponents in tilted
// orientations: a water-like s/p system (an O-H and the H-H pair), a CO-like system with d
// functions and tight cores, and a heavy diatomic with f functions, n = 5 and zeta up to 48.6. Also checked: the patch holds exactly the canonical two-centre slots,
// and an atom pair with a g function is skipped.

#include "fourier_sto/two_centre_eri.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <tuple>
#include <vector>

namespace {

#include "two_centre_refs.inc"

    int failures = 0;

    void check(bool ok, const char* what) {
        if (!ok) {
            std::printf("FAIL: %s\n", what);
            ++failures;
        }
    }

    struct Basis {
        std::vector<i32> centre;
        std::vector<i16> n, l, m;
        std::vector<f64> zeta;
        std::vector<i32> lut;
        usize            n_pairs = 0;

        int add(int c, int nn, int ll, int mm, double z) {
            for (usize i = 0; i < n.size(); ++i) {
                if (centre[i] == c && n[i] == nn && l[i] == ll && m[i] == mm && zeta[i] == z) {
                    return static_cast<int>(i);
                }
            }
            centre.push_back(c);
            n.push_back(static_cast<i16>(nn));
            l.push_back(static_cast<i16>(ll));
            m.push_back(static_cast<i16>(mm));
            zeta.push_back(z);
            return static_cast<int>(n.size() - 1);
        }

        void finish() {
            const usize nb = n.size();
            lut.assign(nb * nb, 0);
            for (usize i = 0; i < nb; ++i) {
                for (usize j = 0; j < nb; ++j) {
                    const usize a = std::min(i, j), b = std::max(i, j);
                    lut[i * nb + j] = static_cast<i32>(b * (b + 1) / 2 + a);
                }
            }
            n_pairs = nb * (nb + 1) / 2;
        }

        [[nodiscard]] u64 slot(int i, int j, int k, int q) const {
            const usize nb = n.size();
            u64         p  = static_cast<u64>(lut[static_cast<usize>(i) * nb + static_cast<usize>(j)]);
            u64         r  = static_cast<u64>(lut[static_cast<usize>(k) * nb + static_cast<usize>(q)]);
            if (p > r) {
                std::swap(p, r);
            }
            return p * (2 * n_pairs - p + 1) / 2 + (r - p);
        }

        fourier_sto::TwoCentrePatch patch(const double (&c)[2][3]) const {
            const std::vector<i32> ids{0, 1};
            const std::vector<f64> xyz{c[0][0], c[0][1], c[0][2], c[1][0], c[1][1], c[1][2]};
            return fourier_sto::build_two_centre_patch(centre, n, l, m, zeta, ids, xyz, lut, n_pairs);
        }
    };

    void reference_values() {
        for (const RefSystem& sys : kRefSystems) {
            Basis basis;
            std::vector<std::array<int, 4>> quartets;
            for (int e = 0; e < sys.count; ++e) {
                std::array<int, 4> q{};
                for (int k = 0; k < 4; ++k) {
                    const RefOrbital& o = sys.entries[e].o[k];
                    q[static_cast<usize>(k)] = basis.add(o.centre, o.n, o.l, o.m, o.zeta);
                }
                quartets.push_back(q);
            }
            basis.finish();
            const auto patch = basis.patch(sys.centres);

            // Exactly the canonical two-centre slots, ascending.
            usize expected = 0;
            const usize nb = basis.n.size();
            for (usize p = 0; p < basis.n_pairs; ++p) {
                for (usize q = p; q < basis.n_pairs; ++q) {
                    // decode pair indices back to orbitals
                    auto decode = [](usize x) {
                        usize b = static_cast<usize>((std::sqrt(8.0 * static_cast<double>(x) + 1.0) - 1.0) / 2.0);
                        while (b * (b + 1) / 2 > x) --b;
                        while ((b + 1) * (b + 2) / 2 <= x) ++b;
                        return std::pair<usize, usize>{x - b * (b + 1) / 2, b};
                    };
                    const auto [i, j] = decode(p);
                    const auto [k, r] = decode(q);
                    const bool a = basis.centre[i] == 0 || basis.centre[j] == 0 || basis.centre[k] == 0 || basis.centre[r] == 0;
                    const bool b = basis.centre[i] == 1 || basis.centre[j] == 1 || basis.centre[k] == 1 || basis.centre[r] == 1;
                    expected += a && b;
                }
            }
            (void)nb;
            check(patch.slots.size() == expected, "patch holds every canonical two-centre slot once");
            check(std::ranges::is_sorted(patch.slots) && std::ranges::adjacent_find(patch.slots) == patch.slots.end(),
                  "slots ascending and unique");

            double worst_abs = 0.0, worst_rel = 0.0;
            for (int e = 0; e < sys.count; ++e) {
                const auto& q    = quartets[static_cast<usize>(e)];
                const u64   s    = basis.slot(q[0], q[1], q[2], q[3]);
                const auto  it   = std::ranges::lower_bound(patch.slots, s);
                const double ref = sys.entries[e].value;
                if (it == patch.slots.end() || *it != s) {
                    check(false, "reference quartet present in the patch");
                    continue;
                }
                const double v   = patch.values[static_cast<usize>(it - patch.slots.begin())];
                const double err = std::abs(v - ref);
                worst_abs        = std::max(worst_abs, err);
                if (std::abs(ref) > 1e-6) {
                    worst_rel = std::max(worst_rel, err / std::abs(ref));
                }
                if (err > 2e-12 * std::abs(ref) + 1e-13) {
                    std::printf("  %s entry %d: %.16g vs reference %.16g (diff %.2e)\n", sys.name, e, v, ref, v - ref);
                    check(false, "two-centre value within 2e-12 rel + 1e-13 abs of gto-eri");
                }
            }
            std::printf("%-18s %4d refs, %7zu slots, max |err| %.1e, max rel (|I|>1e-6) %.1e, %.0f ms\n", sys.name,
                        sys.count, patch.slots.size(), worst_abs, worst_rel, patch.evaluate_ms);
        }
    }

    void skips_g_functions() {
        Basis basis;
        basis.add(0, 1, 0, 0, 1.0);
        basis.add(0, 5, 4, 0, 2.0); // g
        basis.add(1, 1, 0, 0, 1.2);
        basis.finish();
        const double c[2][3] = {{0, 0, 0}, {0, 0, 1.4}};
        const auto   patch   = basis.patch(c);
        check(patch.skipped_pairs == 1 && patch.atom_pairs == 0 && patch.slots.empty(), "a pair with g is skipped");
    }

} // namespace

int main() {
    reference_values();
    skips_g_functions();
    if (failures) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("all two-centre checks passed\n");
    return 0;
}

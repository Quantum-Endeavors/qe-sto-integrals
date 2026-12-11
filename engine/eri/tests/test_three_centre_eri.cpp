// Exact-potential (AA|BC) ERIs (src/fourier_sto/three_centre_eri.cpp) against gto-eri, on the
// GPU evaluator (the only one this engine ships). Exits 77 (skipped) without a CUDA device.
//
// The references (tests/three_centre_refs.inc) are every (AA|BC) entry of two dataset clusters
// with tight functions (zeta up to 137), where the contraction is off by up to 1e-3. Also checked:
// the patch holds exactly the canonical (AA|BC) slots, its values do not depend on the thread
// count, and the selection (keep_zeta / keep_lsum) only drops entries (the rest move by quadrature
// noise only: the grid follows the selected pairs).

#include "fourier_sto/three_centre_eri.hpp"
#include "fourier_sto/cuda/three_centre.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <vector>

namespace {

#include "three_centre_refs.inc"

    int failures = 0;

    void check(bool ok, const char* what) {
        if (!ok) {
            std::printf("FAIL: %s\n", what);
            ++failures;
        }
    }

    struct Problem {
        std::vector<i32> centre_of, centres;
        std::vector<i16> n, l, m;
        std::vector<f64> zeta, xyz;
        std::vector<i32> lut;
        usize            n_pairs = 0;

        explicit Problem(const RefCluster& c) {
            for (const RefOrbital& o : c.orbitals) {
                centre_of.push_back(o.centre);
                n.push_back(static_cast<i16>(o.n));
                l.push_back(static_cast<i16>(o.l));
                m.push_back(static_cast<i16>(o.m));
                zeta.push_back(o.zeta);
            }
            for (int i = 0; i < 3; ++i) {
                centres.push_back(i);
                xyz.insert(xyz.end(), c.xyz[i], c.xyz[i] + 3);
            }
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
            const u64   p  = static_cast<u64>(lut[static_cast<usize>(i) * nb + static_cast<usize>(j)]);
            const u64   r  = static_cast<u64>(lut[static_cast<usize>(k) * nb + static_cast<usize>(q)]);
            const u64   lo = std::min(p, r), hi = std::max(p, r);
            return lo * (2 * n_pairs - lo + 1) / 2 + (hi - lo);
        }

        [[nodiscard]] fourier_sto::ThreeCentrePatch patch(const fourier_sto::ThreeCentreOptions& options) const {
            return fourier_sto::build_three_centre_patch(centre_of, n, l, m, zeta, centres, xyz, lut, n_pairs, options);
        }
    };

    std::map<u64, f64> as_map(const fourier_sto::ThreeCentrePatch& p) {
        std::map<u64, f64> out;
        for (usize i = 0; i < p.slots.size(); ++i) {
            out[p.slots[i]] = p.values[i];
        }
        return out;
    }

} // namespace

int main() {
    fourier_sto::cuda::enable_three_centre_device();
    const auto devices = fourier_sto::make_three_centre_devices(1);
    if (devices.empty()) {
        std::printf("three-centre ERIs: no CUDA device, skipped\n");
        return 77;
    }
    for (const RefCluster& c : reference_clusters()) {
        const Problem                      problem{c};
        fourier_sto::ThreeCentreOptions    options;
        options.devices = devices;
        const fourier_sto::ThreeCentrePatch patch = problem.patch(options);
        const auto                         values = as_map(patch);
        std::printf("%s: %zu entries, %zu triples, %zu grid points, %.0f ms\n", c.name, patch.slots.size(), patch.triples,
                    patch.grid_points, patch.evaluate_ms);

        // Exactly the canonical (AA|BC) slots, each against gto-eri.
        std::map<u64, f64> refs;
        for (const RefEntry& e : c.refs) {
            refs[problem.slot(e.i, e.j, e.k, e.l)] = e.value;
        }
        // Every canonical (AA|BC) slot (the dataset stores a subset of them).
        std::map<u64, int> canonical;
        const int          nb = static_cast<int>(problem.n.size());
        for (int i = 0; i < nb; ++i) {
            for (int j = 0; j <= i; ++j) {
                for (int k = 0; k < nb; ++k) {
                    for (int q = 0; q <= k; ++q) {
                        const i32 a = problem.centre_of[i], b = problem.centre_of[j];
                        const i32 x = problem.centre_of[k], y = problem.centre_of[q];
                        if ((a == b && x != y && x != a && y != a) || (x == y && a != b && a != x && b != x)) {
                            canonical[problem.slot(i, j, k, q)] = 1;
                        }
                    }
                }
            }
        }
        check(values.size() == canonical.size(), "the patch holds exactly the (AA|BC) slots");
        bool all_canonical = true;
        for (const auto& [slot, value] : values) {
            all_canonical = all_canonical && canonical.contains(slot);
        }
        check(all_canonical, "no other slot is in the patch");
        f64 worst = 0.0;
        for (const auto& [slot, value] : refs) {
            const auto it = values.find(slot);
            check(it != values.end(), "every (AA|BC) slot is in the patch");
            if (it != values.end()) {
                worst = std::max(worst, std::abs(it->second - value));
            }
        }
        std::printf("  max |patch - gto-eri| %.2e\n", worst);
        check(worst < 2e-12, "values within 2e-12 of gto-eri");

        // The thread count does not change a value.
        fourier_sto::ThreeCentreOptions one_thread = options;
        one_thread.threads                         = 1;
        check(as_map(problem.patch(one_thread)) == values, "bitwise the same with one host thread");

        // Selection keeps a subset, with the same values.
        fourier_sto::ThreeCentreOptions selective = options;
        selective.keep_zeta                       = 200.0; // every function of these clusters
        selective.keep_lsum                       = 1;     // so the s-s and s-p pairs of A keep the contraction's values
        const fourier_sto::ThreeCentrePatch some  = problem.patch(selective);
        check(some.slots.size() < patch.slots.size(), "keep_zeta / keep_lsum drop the low-l A pairs");
        check(some.shell_pairs_evaluated < some.shell_pairs_total, "fewer shell pairs evaluated");
        // The grid follows the selected pairs (radial range, pruning), so values agree to quadrature accuracy.
        f64 drift = 0.0;
        bool found = true;
        for (usize i = 0; i < some.slots.size(); ++i) {
            const auto it = values.find(some.slots[i]);
            found         = found && it != values.end();
            if (it != values.end()) {
                drift = std::max(drift, std::abs(it->second - some.values[i]));
            }
        }
        check(found && drift < 1e-13, "a selected entry has the unselected run's value");
        std::printf("  keep l_sum <= 1: %zu of %zu entries, %zu of %zu shell pairs, max change %.1e\n", some.slots.size(),
                    patch.slots.size(), some.shell_pairs_evaluated, some.shell_pairs_total, drift);
    }
    if (failures == 0) {
        std::printf("three-centre ERIs: all checks passed\n");
    }
    return failures == 0 ? 0 : 1;
}

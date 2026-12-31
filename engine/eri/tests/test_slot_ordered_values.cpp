/*
 * SlotOrderedValues against the definition of slot_index (docs/conventions.md): a tensor in a scrambled
 * pair order, written in uneven ranges into a file that already holds another dataset.
 */

#include "fourier_sto/slot_ordered_values.hpp"

#include <H5Cpp.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

    using namespace fourier_sto;

    int failures = 0;

    void expect(bool ok, const char* what) {
        std::printf("%s %s\n", ok ? "ok    " : "FAILED", what);
        failures += ok ? 0 : 1;
    }

    [[nodiscard]] bool throws(const std::function<void()>& action) {
        try {
            action();
        } catch (const std::exception&) {
            return true;
        }
        return false;
    }

    [[nodiscard]] usize pair_index(usize i, usize j) {
        const auto [low, high] = std::minmax(i, j);
        return high * (high + 1) / 2 + low;
    }

} // namespace

int main() {
    constexpr usize kBasis  = 40;
    constexpr usize kPairs  = kBasis * (kBasis + 1) / 2;
    constexpr usize kValues = kPairs * (kPairs + 1) / 2;
    const auto path = std::filesystem::temp_directory_path() / ("slot-ordered-" + std::to_string(::getpid()) + ".h5");

    std::mt19937_64  random(3);
    std::vector<i32> ids(kPairs);
    std::iota(ids.begin(), ids.end(), 0);
    std::ranges::shuffle(ids, random);
    std::vector<i32>   lut(kBasis * kBasis);
    std::vector<usize> pair_of(kPairs);
    for (usize i = 0; i < kBasis; ++i) {
        for (usize j = 0; j <= i; ++j) {
            const i32 id        = ids[pair_index(i, j)];
            lut[i * kBasis + j] = id;
            lut[j * kBasis + i] = id;
            pair_of[id]         = pair_index(i, j);
        }
    }
    // Entry (p, q) holds its own slot, so the finished dataset must read 0, 1, 2, ...
    std::vector<f64> packed;
    for (usize p = 0; p < kPairs; ++p) {
        for (usize q = p; q < kPairs; ++q) {
            packed.push_back(static_cast<f64>(pair_index(pair_of[p], pair_of[q])));
        }
    }

    const auto in_order = [&](const char* name) {
        std::vector<f64> values(kValues);
        H5::H5File{path.string(), H5F_ACC_RDONLY}.openDataSet(name).read(values.data(), H5::PredType::NATIVE_DOUBLE);
        for (usize i = 0; i < kValues; ++i) {
            if (values[i] != static_cast<f64>(i)) {
                return false;
            }
        }
        return true;
    };

    for (const char* name : {"eri", "eri_lr"}) { // the second goes into the file that the first created
        std::vector<f64> contracted = packed;
        std::vector<u64> replaced;
        std::vector<f64> exact;
        for (usize i = 5; i < kValues; i += 7) {
            replaced.push_back(i);
            exact.push_back(packed[i]);
            contracted[i] = -1.0;
        }
        SlotOrderedValues values{path, name, lut, kBasis};
        const usize       bounds[] = {0, 1, 13, 20000, 20001, 260000, kValues};
        for (usize r = 0; r + 1 < std::size(bounds); ++r) {
            values.write(bounds[r], std::span<const f64>{contracted}.subspan(bounds[r], bounds[r + 1] - bounds[r]));
        }
        values.overwrite(replaced, exact);
        values.finish();
        expect(in_order(name), name);
    }
    expect(in_order("eri"), "the second dataset leaves the first alone");

    expect(throws([&] {
               SlotOrderedValues values{path, "short", lut, kBasis};
               values.write(0, std::span<const f64>{packed}.first(kValues - 1));
               values.finish();
           }), "a missing entry is an error");
    expect(throws([&] {
               std::vector<f64> bad = packed;
               bad[100]             = std::numeric_limits<f64>::quiet_NaN();
               SlotOrderedValues values{path, "bad", lut, kBasis};
               values.write(0, bad);
               values.finish();
           }), "a value that is not finite is an error");
    expect(throws([&] { SlotOrderedValues(path, "eri", lut, kBasis); }), "an existing dataset is not replaced");
    lut[1] = lut[kBasis] = lut[0];
    expect(throws([&] { SlotOrderedValues(path, "pairs", lut, kBasis); }), "a repeated pair ID is an error");

    std::filesystem::remove(path);
    return failures == 0 ? 0 : 1;
}

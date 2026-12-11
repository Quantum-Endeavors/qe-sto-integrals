#include "cudax/device_buf.cuh"
#include "cudax/runtime.hpp"

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {

    constexpr int kSkipExitCode = 77;

    // Compile-time API contract: move-only ownership, trivially copyable views.
    static_assert(!std::is_copy_constructible_v<cudax::DeviceBuf<f64>>);
    static_assert(!std::is_copy_assignable_v<cudax::DeviceBuf<f64>>);
    static_assert(std::is_move_constructible_v<cudax::DeviceBuf<f64>>);
    static_assert(std::is_move_assignable_v<cudax::DeviceBuf<f64>>);
    static_assert(std::is_trivially_copyable_v<cuda::std::span<f64>>);
    static_assert(std::is_trivially_copyable_v<cudax::DeviceMdArray<f64, 3>>);

    int failures = 0;

    void expect(bool condition, std::string_view message) {
        if (!condition) {
            std::fprintf(stderr, "FAILED: %.*s\n", static_cast<int>(message.size()),
                         message.data());
            ++failures;
        }
    }

    /** A kernel taking the views by value, exercising device-side indexing. */
    __global__ void fill_kernel(cudax::DeviceMdArray<f64, 3> values) {
        const u64 index = blockIdx.x * u64{blockDim.x} + threadIdx.x;
        const u64 total = values.extent(0) * values.extent(1) * values.extent(2);
        if (index < total) {
            const u64 k = index % values.extent(2);
            const u64 j = (index / values.extent(2)) % values.extent(1);
            const u64 i = index / (values.extent(1) * values.extent(2));
            values(i, j, k) = static_cast<f64>(100 * i + 10 * j + k);
        }
    }

} // namespace

int main() {
    if (!cudax::runtime_available()) {
        std::printf("SKIPPED: no CUDA device is available\n");
        return kSkipExitCode;
    }

    const auto info = cudax::device_info();
    std::printf("device: %s (sm_%d%d), %d SMs\n", info.name.c_str(), info.compute_major,
                info.compute_minor, info.multiprocessors);
    expect(info.total_bytes > 0 && info.free_bytes <= info.total_bytes, "device memory query");

    // Round trip.
    std::vector<f64> host(1024);
    std::iota(host.begin(), host.end(), 0.0);
    cudax::DeviceBuf<f64> buffer{host.size()};
    expect(buffer.size() == 1024 && buffer.size_bytes() == 1024 * sizeof(f64), "sizes");
    buffer.copy_from_host(host);
    std::vector<f64> back(host.size(), -1.0);
    buffer.copy_to_host(back);
    expect(back == host, "host -> device -> host round trip");

    // zero().
    buffer.zero();
    buffer.copy_to_host(back);
    expect(std::all_of(back.begin(), back.end(), [](f64 v) { return v == 0.0; }), "zero()");

    // Size-mismatch copies are rejected.
    bool threw = false;
    try {
        std::vector<f64> wrong(3);
        buffer.copy_from_host(wrong);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    expect(threw, "size-mismatched copy throws");

    // Move semantics transfer ownership.
    f64* const           pointer = buffer.data();
    cudax::DeviceBuf<f64> moved{std::move(buffer)};
    expect(moved.data() == pointer && moved.size() == 1024, "move constructor");
    expect(buffer.data() == nullptr && buffer.empty(), "moved-from is empty");
    buffer = std::move(moved);
    expect(buffer.data() == pointer && buffer.size() == 1024, "move assignment");

    // C-order view layout: the (i, j, k) element sits at i*12 + j*4 + k.
    auto view = buffer.view(4, 3, 4);
    expect(view.extent(0) == 4 && view.extent(1) == 3 && view.extent(2) == 4, "view extents");
    expect(&view(1, 2, 3) - view.data_handle() == 1 * 12 + 2 * 4 + 3, "layout_right strides");

    // Device-side writes through a by-value view.
    fill_kernel<<<(48 + 127) / 128, 128>>>(buffer.view(4, 3, 4));
    CUDAX_CHECK(cudaGetLastError());
    CUDAX_CHECK(cudaDeviceSynchronize());
    buffer.copy_to_host(back);
    expect(back[0] == 0.0 && back[1 * 12 + 2 * 4 + 3] == 123.0 && back[47] == 323.0,
           "kernel writes through the mdspan view");

    // Empty buffers are inert.
    cudax::DeviceBuf<f64> empty;
    empty.zero();
    expect(empty.data() == nullptr && empty.empty(), "default-constructed buffer");

    return failures == 0 ? 0 : 1;
}

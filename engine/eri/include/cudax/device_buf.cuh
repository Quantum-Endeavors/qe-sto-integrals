#pragma once

/*
 * Move-only RAII ownership of one typed device allocation, plus non-owning
 * cuda::std views over it.
 *
 * A DeviceBuf is the only thing that allocates or frees device memory; the
 * span/mdspan views it hands out are trivially copyable descriptors that are
 * safe to pass to kernels by value and never own anything. At a cuBLAS-style
 * API boundary, data() (or view(...).data_handle()) is the intended escape
 * hatch, because those APIs require a raw address; scheduling code above the
 * kernels should stay on the typed views.
 *
 * Allocation uses cudaMalloc/cudaFree: every buffer in the contraction is
 * created during setup, never inside the hot task/chunk loop. A later
 * stream-ordered pool (cudaMallocAsync) can replace these two calls without
 * touching the view API.
 *
 * CUDA-including header; the views are cuda::std (libcu++) types, which
 * compile under nvcc and plain host compilers alike — consumers only need
 * the CUDA include directories, which the cudax link target propagates.
 * Compiles as C++20 under nvcc 12.x.
 */

#include "cudax/check.cuh"
#include "types.hpp"

#include <cuda/std/mdspan>
#include <cuda/std/span>
#include <span>
#include <stdexcept>
#include <utility>

namespace cudax {

    /**
     * Device-callable dense C-order (layout_right) view of rank Rank.
     *
     * The index type is u64, mirroring the host-side fourier_sto::MdArray, so
     * extents move between the two worlds without conversion.
     */
    template<typename T, usize Rank>
    using DeviceMdArray =
        cuda::std::mdspan<T, cuda::std::dextents<u64, Rank>, cuda::std::layout_right>;

    /**
     * Overwrite every DeviceBuf with zeros before it is freed: set by a process that works for several
     * users in turn, because CUDA hands freed memory to the next allocation as it is.
     */
    inline bool clear_freed_memory = false;

    template<typename T>
    class DeviceBuf {
      public:
        DeviceBuf() = default;

        explicit DeviceBuf(usize count) : count_(count) {
            if (count_ != 0) {
                void* pointer = nullptr;
                CUDAX_CHECK(cudaMalloc(&pointer, count_ * sizeof(T)));
                ptr_ = static_cast<T*>(pointer);
            }
        }

        ~DeviceBuf() {
            release();
        }

        DeviceBuf(DeviceBuf&& other) noexcept :
            ptr_(std::exchange(other.ptr_, nullptr)), count_(std::exchange(other.count_, 0)) { }

        DeviceBuf& operator=(DeviceBuf&& other) noexcept {
            if (this != &other) {
                release();
                ptr_   = std::exchange(other.ptr_, nullptr);
                count_ = std::exchange(other.count_, 0);
            }
            return *this;
        }

        DeviceBuf(const DeviceBuf&)            = delete;
        DeviceBuf& operator=(const DeviceBuf&) = delete;

        [[nodiscard]] usize size() const noexcept {
            return count_;
        }
        [[nodiscard]] usize size_bytes() const noexcept {
            return count_ * sizeof(T);
        }
        [[nodiscard]] bool empty() const noexcept {
            return count_ == 0;
        }
        [[nodiscard]] T* data() noexcept {
            return ptr_;
        }
        [[nodiscard]] const T* data() const noexcept {
            return ptr_;
        }

        [[nodiscard]] cuda::std::span<T> span() noexcept {
            return {ptr_, count_};
        }
        [[nodiscard]] cuda::std::span<const T> span() const noexcept {
            return {ptr_, count_};
        }

        /** Dense C-order view; the extents' product must not exceed size(). */
        template<typename... Extents>
        [[nodiscard]] DeviceMdArray<T, sizeof...(Extents)> view(Extents... extents) noexcept {
            return DeviceMdArray<T, sizeof...(Extents)>(ptr_, static_cast<u64>(extents)...);
        }
        template<typename... Extents>
        [[nodiscard]] DeviceMdArray<const T, sizeof...(Extents)>
        view(Extents... extents) const noexcept {
            return DeviceMdArray<const T, sizeof...(Extents)>(ptr_, static_cast<u64>(extents)...);
        }

        void zero() {
            if (count_ != 0) {
                CUDAX_CHECK(cudaMemset(ptr_, 0, size_bytes()));
            }
        }

        void copy_from_host(std::span<const T> source) {
            require_size(source.size());
            if (count_ != 0) {
                CUDAX_CHECK(
                    cudaMemcpy(ptr_, source.data(), size_bytes(), cudaMemcpyHostToDevice));
            }
        }

        void copy_to_host(std::span<T> destination) const {
            require_size(destination.size());
            if (count_ != 0) {
                CUDAX_CHECK(
                    cudaMemcpy(destination.data(), ptr_, size_bytes(), cudaMemcpyDeviceToHost));
            }
        }

      private:
        void require_size(usize other) const {
            if (other != count_) {
                throw std::invalid_argument("DeviceBuf copy size mismatch");
            }
        }

        // Freeing in a destructor must not throw; a failed cudaFree here (e.g.
        // after the context is already gone at process exit) is ignored.
        void release() noexcept {
            if (ptr_ != nullptr) {
                if (clear_freed_memory) {
                    (void)cudaMemset(ptr_, 0, size_bytes());
                    (void)cudaDeviceSynchronize();
                }
                (void)cudaFree(ptr_);
                ptr_ = nullptr;
            }
            count_ = 0;
        }

        T*    ptr_   = nullptr;
        usize count_ = 0;
    };

} // namespace cudax

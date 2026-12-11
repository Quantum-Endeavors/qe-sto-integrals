#pragma once

/*
 * Move-only RAII ownership of one typed page-locked (pinned) host
 * allocation — the host-side sibling of DeviceBuf. Pinned memory doubles as
 * the staging buffer for staged-resident and streaming radial loads, where
 * the same bounded allocation is reused for every slab.
 *
 * CUDA-runtime-including header; compiles under nvcc and host compilers.
 */

#include "cudax/check.cuh"
#include "types.hpp"

#include <span>
#include <utility>

namespace cudax {

    template<typename T>
    class PinnedBuf {
      public:
        PinnedBuf() = default;

        explicit PinnedBuf(usize count) : count_(count) {
            if (count_ != 0) {
                void* pointer = nullptr;
                CUDAX_CHECK(cudaMallocHost(&pointer, count_ * sizeof(T)));
                ptr_ = static_cast<T*>(pointer);
            }
        }

        ~PinnedBuf() {
            release();
        }

        PinnedBuf(PinnedBuf&& other) noexcept :
            ptr_(std::exchange(other.ptr_, nullptr)), count_(std::exchange(other.count_, 0)) { }

        PinnedBuf& operator=(PinnedBuf&& other) noexcept {
            if (this != &other) {
                release();
                ptr_   = std::exchange(other.ptr_, nullptr);
                count_ = std::exchange(other.count_, 0);
            }
            return *this;
        }

        PinnedBuf(const PinnedBuf&)            = delete;
        PinnedBuf& operator=(const PinnedBuf&) = delete;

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
        [[nodiscard]] std::span<T> span() noexcept {
            return {ptr_, count_};
        }
        [[nodiscard]] std::span<const T> span() const noexcept {
            return {ptr_, count_};
        }

      private:
        void release() noexcept {
            if (ptr_ != nullptr) {
                (void)cudaFreeHost(ptr_);
                ptr_ = nullptr;
            }
            count_ = 0;
        }

        T*    ptr_   = nullptr;
        usize count_ = 0;
    };

} // namespace cudax

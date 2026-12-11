#pragma once

/*
 * RAII CUDA stream and a paired-event stage timer — the two small utilities
 * the contraction backend holds as direct members.
 *
 * CUDA-runtime-including header: any TU using it must see the CUDA include
 * directories (plain C++ TUs get them transitively from the cudax target).
 */

#include "cudax/check.cuh"
#include "types.hpp"

#include <cuda_runtime.h>

namespace cudax {

    /** Move-free RAII wrapper for one compute stream. */
    class Stream {
      public:
        Stream() {
            CUDAX_CHECK(cudaStreamCreate(&stream_));
        }
        ~Stream() {
            if (stream_ != nullptr) {
                (void)cudaStreamDestroy(stream_);
            }
        }
        Stream(const Stream&)            = delete;
        Stream& operator=(const Stream&) = delete;

        [[nodiscard]] cudaStream_t get() const noexcept {
            return stream_;
        }

      private:
        cudaStream_t stream_ = nullptr;
    };

    /** Movable RAII wrapper for one synchronization-only CUDA event. */
    class Event {
      public:
        Event() {
            CUDAX_CHECK(cudaEventCreateWithFlags(&event_, cudaEventDisableTiming));
        }
        ~Event() {
            if (event_ != nullptr) {
                (void)cudaEventDestroy(event_);
            }
        }
        Event(Event&& other) noexcept : event_(other.event_) {
            other.event_ = nullptr;
        }
        Event& operator=(Event&& other) noexcept {
            if (this != &other) {
                if (event_ != nullptr) {
                    (void)cudaEventDestroy(event_);
                }
                event_       = other.event_;
                other.event_ = nullptr;
            }
            return *this;
        }
        Event(const Event&)            = delete;
        Event& operator=(const Event&) = delete;

        [[nodiscard]] cudaEvent_t get() const noexcept {
            return event_;
        }

      private:
        cudaEvent_t event_ = nullptr;
    };

    /** Paired CUDA events accumulating one stage's elapsed time. */
    class StageTimer {
      public:
        StageTimer() {
            CUDAX_CHECK(cudaEventCreate(&begin_));
            CUDAX_CHECK(cudaEventCreate(&end_));
        }
        ~StageTimer() {
            (void)cudaEventDestroy(begin_);
            (void)cudaEventDestroy(end_);
        }
        StageTimer(const StageTimer&)            = delete;
        StageTimer& operator=(const StageTimer&) = delete;

        /**
         * Run `launch` on `stream`; when `enabled`, bracket it with events
         * and add the elapsed milliseconds to `accumulator` (this
         * synchronizes on the end event).
         */
        template<typename Launch>
        void time(bool enabled, cudaStream_t stream, f64& accumulator, Launch&& launch) {
            if (!enabled) {
                launch();
                return;
            }
            CUDAX_CHECK(cudaEventRecord(begin_, stream));
            launch();
            CUDAX_CHECK(cudaEventRecord(end_, stream));
            CUDAX_CHECK(cudaEventSynchronize(end_));
            float elapsed = 0.0F;
            CUDAX_CHECK(cudaEventElapsedTime(&elapsed, begin_, end_));
            accumulator += elapsed;
        }

      private:
        cudaEvent_t begin_ = nullptr;
        cudaEvent_t end_   = nullptr;
    };

} // namespace cudax

#pragma once

/*
 * Wall time per stage of a GPU computation, for finding what to speed up. Off unless the environment
 * variable QE_STO_PROFILE is set: a lap waits for the device, which costs the overlap between stages.
 */

#include "cudax/check.cuh"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace cudax {

    class StageClock {
      public:
        explicit StageClock(const char* scope) : scope_(scope), on_(std::getenv("QE_STO_PROFILE") != nullptr) {
            if (on_) restart();
        }

        /** Prints "profile: SCOPE | STAGE x.xxx ms", the time since the last lap, on stderr. */
        void lap(const char* stage) {
            if (!on_) return;
            const auto last = start_;
            restart();
            std::fprintf(stderr, "profile: %s | %s %.3f ms\n", scope_, stage,
                         std::chrono::duration<double, std::milli>(start_ - last).count());
        }

      private:
        void restart() {
            CUDAX_CHECK(cudaDeviceSynchronize());
            start_ = std::chrono::steady_clock::now();
        }

        const char*                           scope_;
        bool                                  on_;
        std::chrono::steady_clock::time_point start_;
    };

} // namespace cudax

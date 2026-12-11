// In-process uncertified momentum tail for ft_eri (C++/CUDA port of certified_sto_tail's
// tail-only mode: gpu/poly.py run_gpu(certify=False) + fast.py).
//
// For every unique ERI (p <= q over ft_eri's pair ids) it returns the model tail
// T_K(m_p, m_q) beyond the cutoff K, in ft_eri's packed pair-pair order, as consecutive host
// ranges. Two-centre shell pairs get a symmetric Taylor model of fixed degree (default 6),
// one-atom pairs the exact product, pairs whose whole tail is negligible the zero model. Same
// kernels as the Python engine (round-to-nearest build), same tables (tail_tables_v1.h5, from
// export_tables.py); no certificate, no bound.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ft_tail {

    struct Center {
        double x, y, z;  // bohr
    };

    struct OrbitalIn {
        int    center;  // row into the centre list (centres in ascending center_id)
        int    n, l, m;
        double zeta;
    };

    struct Options {
        double k_max       = 40.0;
        int    degree      = 4;      // symmetric Taylor degree of every two-centre model (4: model error
                                     // <= 7e-15 at K = 40, <= 3e-17 at K = 64, against degree 10)
        double tolerance   = 1e-10;  // only sets which pairs are negligible (zero model)
        bool   shift_on    = true;   // false: never shift the series centre (the earlier behaviour: jobs with
                                     // 2 zeta_max / k_max > 0.8 are refused, every other result unchanged)
        double row_budget  = 4e7;    // doubles per (rows x columns) contraction block
        double hgen_budget = 3e7;    // doubles per kernel block
        // Called (on the calling thread) just before the GPU-heavy contraction stage: a host program
        // running its own big kernels can hold the tail here until its GPU work is done, so the two
        // never compete for the device (ft_eri releases it when its contraction finishes).
        std::function<void()> wait_before_contraction;
        // When set, each packed block is handed over on the device (pointer valid until the call
        // returns; work on `stream` is ordered before the block is freed) instead of being copied to
        // the host for the RangeSink.
        std::function<void(size_t offset, const double* device_values, size_t count, cudaStream_t stream)> device_sink;
    };

    struct Timings {
        double setup_ms = 0, spectra_ms = 0, rotate_ms = 0, keys_ms = 0, wait_ms = 0, contract_ms = 0, output_ms = 0, total_ms = 0;
        size_t n_keys = 0, n_lab_entries = 0, n_pairs = 0;
    };

    // values[0..count) = tail of packed entries [offset, offset + count), in increasing offset order.
    using RangeSink = std::function<void(size_t offset, const double* values, size_t count)>;

    // dst[i] += src[i], i < n, on `stream` (device pointers): for a host program without its own kernels.
    void device_add(double* dst, const double* src, size_t n, cudaStream_t stream);

    class TailModel {
      public:
        explicit TailModel(const std::string& tables_path);
        ~TailModel();
        TailModel(const TailModel&)            = delete;
        TailModel& operator=(const TailModel&) = delete;

        // Runs on its own CUDA stream (safe beside other work on the device).
        Timings run(const std::vector<Center>& centers, const std::vector<OrbitalIn>& orbitals, const Options& options,
                    const RangeSink& sink);

        struct Impl;

      private:
        std::unique_ptr<Impl> impl_;
    };

}  // namespace ft_tail

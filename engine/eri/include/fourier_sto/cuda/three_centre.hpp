#pragma once

/*
 * The CUDA evaluator of the (AA|BC) pass (src/fourier_sto/cuda/three_centre.cu). CUDA-free
 * header: a driver calls enable_three_centre_device() once at startup, and every later
 * PackedEriWriter with ThreeCentreMode::exact evaluates its triples on device 0 (the pass fails when
 * no device is usable: there is no host evaluator).
 */

namespace fourier_sto::cuda {

    /** Install the CUDA evaluator's factory (fourier_sto::set_three_centre_device_factory). */
    void enable_three_centre_device();

} // namespace fourier_sto::cuda

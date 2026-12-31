#pragma once

namespace sto_dft {

    /**
     * Limits OpenMP and BLAS to the CPUs this process may use, and to the number of threads OpenBLAS
     * can serve (fourier_sto/threads.hpp). OMP_NUM_THREADS can ask for fewer, not for more. Every
     * program that uses this library calls it first: the parallel loops call BLAS from each thread.
     */
    void limit_host_threads();

} // namespace sto_dft

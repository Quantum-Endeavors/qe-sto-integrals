#include "sto_dft/host_threads.hpp"

#include "fourier_sto/threads.hpp"

#include <algorithm>
#include <omp.h>

namespace sto_dft {

    void limit_host_threads() {
        const auto threads = fourier_sto::effective_hardware_threads();
        omp_set_num_threads(std::min(omp_get_max_threads(), static_cast<int>(threads)));
        fourier_sto::limit_blas_threads(threads);
    }

} // namespace sto_dft

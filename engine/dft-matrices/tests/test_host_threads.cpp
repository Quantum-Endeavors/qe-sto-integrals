// A machine with many CPUs: OMP_NUM_THREADS=512 (set by CTest) must not get 512 threads into BLAS at
// once, which corrupts the heap in Ubuntu's OpenBLAS (fourier_sto/threads.hpp).

#include "fourier_sto/threads.hpp"
#include "sto_dft/host_threads.hpp"

#include <algorithm>
#include <cblas.h>
#include <cmath>
#include <cstdio>
#include <omp.h>
#include <vector>

int main() {
    const int asked = omp_get_max_threads();
    sto_dft::limit_host_threads();
    const int allowed = omp_get_max_threads();
    std::printf("%d threads asked for, %d allowed\n", asked, allowed);
    if (asked <= static_cast<int>(fourier_sto::kMaxHostThreads) || allowed > static_cast<int>(fourier_sto::kMaxHostThreads)
        || allowed > static_cast<int>(fourier_sto::effective_hardware_threads()))
        return 1;

    omp_set_num_threads(static_cast<int>(fourier_sto::kMaxHostThreads)); // the most any machine gets
    constexpr int n     = 200;
    double        worst = 0.0;
#pragma omp parallel reduction(max : worst)
    {
        const std::vector<double> ones(n * n, 1.0);
        std::vector<double>       product(n * n);
        for (int repeat = 0; repeat < 10; ++repeat) {
#pragma omp barrier
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0, ones.data(), n, ones.data(), n, 0.0, product.data(), n);
            for (const double x : product) worst = std::max(worst, std::abs(x - n));
        }
    }
    return worst == 0.0 ? 0 : 1;
}

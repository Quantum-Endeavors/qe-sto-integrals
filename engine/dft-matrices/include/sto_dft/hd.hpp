#pragma once

// Marks functions compiled for the host and, in .cu files, for the device: one source for the
// numerics of both paths.
#ifdef __CUDACC__
#define STO_DFT_HD __host__ __device__ inline
#else
#define STO_DFT_HD inline
#endif

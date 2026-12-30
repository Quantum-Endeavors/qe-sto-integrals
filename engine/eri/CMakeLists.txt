# fourier_sto: the contraction library ft_eri builds on. Host part: the plan, the in-memory pair
# cache, the Legendre-coefficient archive reader, the Filon moments, the packed-ERI writer and the
# exact 1-, 2- and 3-centre (AA|BC) passes' host code. CUDA part: the contraction and the (AA|BC)
# grid evaluator.

add_library(fourier_sto STATIC
  src/fourier_sto/hdf5_file.cpp
  src/fourier_sto/radial_dataset.cpp
  src/fourier_sto/pair_cache.cpp
  src/fourier_sto/legendre_coefficients.cpp
  src/fourier_sto/eri_output.cpp
  src/fourier_sto/slot_ordered_values.cpp
  src/fourier_sto/one_centre_eri.cpp
  src/fourier_sto/two_centre_eri.cpp
  src/fourier_sto/three_centre_eri.cpp
  src/fourier_sto/filon.cpp
  src/fourier_sto/threads.cpp
  src/fourier_sto/contraction_plan.cpp
  src/fourier_sto/degree_truncation.cpp
  src/fourier_sto/coupling_tables.cpp
)
target_include_directories(fourier_sto PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${QE_STO_MDSPAN_COMPAT})
target_link_libraries(fourier_sto PUBLIC ${QE_STO_HDF5} mdspan Threads::Threads)
target_compile_options(fourier_sto PRIVATE -Wall -Wextra -Wpedantic)
if(BLAS_FOUND)
  target_compile_definitions(fourier_sto PRIVATE ERI_HAVE_BLAS)
  target_link_libraries(fourier_sto PRIVATE BLAS::BLAS)
endif()

if(QE_STO_CUDA)
  add_library(cudax STATIC src/cudax/device.cu)
  target_include_directories(cudax PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(cudax PUBLIC CUDA::cudart)

  add_library(fourier_sto_cuda STATIC
    src/fourier_sto/cuda/cuda_contraction.cu
    src/fourier_sto/cuda/kernels.cu
    src/fourier_sto/cuda/blas.cu
    src/fourier_sto/cuda/three_centre.cu
  )
  target_link_libraries(fourier_sto_cuda PUBLIC fourier_sto cudax CUDA::cublas CUDA::cudart)
  target_compile_options(fourier_sto_cuda PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>")
endif()

if(QE_STO_TESTS)
  add_subdirectory(tests)
endif()

# Taylor-model momentum tail for three- and four-centre STO ERIs (static library ft_tail), behind
# ft_eri --tail-model. Needs only the CUDA toolkit (cudart, cuBLAS, Thrust). See README.md.
# tail_model.cu #includes the kernel sources (spectra.cu, polyatomic.cu, harm.cu, interval.cuh).
add_library(ft_tail STATIC src/tail_model.cu)
target_include_directories(ft_tail PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
set_target_properties(ft_tail PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17
                      POSITION_INDEPENDENT_CODE ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
# --fmad=false: the same rounding as the reference engine the port was validated against.
target_compile_options(ft_tail PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda --fmad=false -O3>)
target_link_libraries(ft_tail PUBLIC CUDA::cudart CUDA::cublas)

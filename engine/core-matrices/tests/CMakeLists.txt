# Host-side checks (no GPU needed): standalone executables that return non-zero on a failure.
foreach(name IN ITEMS gauss_legendre spherical_harmonics same_center two_center angular)
  add_executable(test_${name} test_${name}.cpp)
  target_link_libraries(test_${name} PRIVATE sto_core_host)
  add_test(NAME core_matrices.${name} COMMAND test_${name})
endforeach()

add_executable(test_grid test_grid.cpp)
target_link_libraries(test_grid PRIVATE sto_core_host)
add_test(NAME core_matrices.grid.host COMMAND test_grid host)

if(QE_STO_CUDA)
  target_compile_definitions(test_grid PRIVATE STO_CORE_HAVE_CUDA)
  target_link_libraries(test_grid PRIVATE sto_core)
  add_test(NAME core_matrices.grid.cuda COMMAND test_grid cuda)
  set_tests_properties(core_matrices.grid.cuda PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu)
  qe_sto_selftest(core_matrices.grid.cuda test_grid cuda)
endif()

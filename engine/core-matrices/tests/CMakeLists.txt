# Host-side checks (no GPU needed): standalone executables that return non-zero on a failure.
foreach(name IN ITEMS gauss_legendre spherical_harmonics radial_grid same_center two_center)
  add_executable(test_${name} test_${name}.cpp)
  target_link_libraries(test_${name} PRIVATE sto_core_host)
  add_test(NAME core_matrices.${name} COMMAND test_${name})
endforeach()

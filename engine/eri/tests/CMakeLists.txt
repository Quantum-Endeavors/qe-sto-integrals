# fourier_sto tests. Host: the one- and two-centre closed forms against independent references,
# the Filon rule, and the shipped Legendre-coefficient archives. GPU: the (AA|BC) pass against
# gto-eri values, and the device buffer.

add_executable(test_one_centre_eri test_one_centre_eri.cpp)
target_link_libraries(test_one_centre_eri PRIVATE fourier_sto)
add_test(NAME eri.one_centre.closed_form COMMAND test_one_centre_eri)

add_executable(test_two_centre_eri test_two_centre_eri.cpp)
target_link_libraries(test_two_centre_eri PRIVATE fourier_sto)
add_test(NAME eri.two_centre.exact COMMAND test_two_centre_eri)

add_executable(test_filon test_filon.cpp)
target_link_libraries(test_filon PRIVATE fourier_sto)
add_test(NAME eri.filon.nodes COMMAND test_filon nodes)
add_test(NAME eri.filon.moments COMMAND test_filon moments)
add_test(NAME eri.filon.bessel COMMAND test_filon bessel)
add_test(NAME eri.filon.long_range COMMAND test_filon long_range)
add_test(NAME eri.filon.operators COMMAND test_filon operators ${QE_STO_LEGENDRE_DIR}/legendre_coefficients_L34.h5)

add_executable(test_degree_truncation test_degree_truncation.cpp)
target_link_libraries(test_degree_truncation PRIVATE fourier_sto)
add_test(NAME eri.degree_truncation COMMAND test_degree_truncation)

add_executable(test_slot_ordered_values test_slot_ordered_values.cpp)
target_link_libraries(test_slot_ordered_values PRIVATE fourier_sto)
add_test(NAME eri.slot_ordered_values COMMAND test_slot_ordered_values)

add_executable(test_legendre_coefficients test_legendre_coefficients.cpp)
target_link_libraries(test_legendre_coefficients PRIVATE fourier_sto)
foreach(L IN ITEMS 26 34 38)
  add_test(NAME eri.legendre.l${L} COMMAND test_legendre_coefficients real ${QE_STO_LEGENDRE_DIR}/legendre_coefficients_L${L}.h5 ${L})
endforeach()

if(QE_STO_CUDA)
  add_executable(test_three_centre_eri test_three_centre_eri.cpp)
  target_link_libraries(test_three_centre_eri PRIVATE fourier_sto_cuda fourier_sto cudax)
  add_test(NAME eri.three_centre.exact COMMAND test_three_centre_eri)
  set_tests_properties(eri.three_centre.exact PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu)
  qe_sto_selftest(eri.three_centre.exact test_three_centre_eri)

  add_executable(test_device_buf test_device_buf.cu)
  target_link_libraries(test_device_buf PRIVATE cudax)
  add_test(NAME eri.cudax.device_buf COMMAND test_device_buf)
  set_tests_properties(eri.cudax.device_buf PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu)
  qe_sto_selftest(eri.cudax.device_buf test_device_buf)
endif()

# Copyright (c) 2019 AUTHORS
#
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

##############################################################################
# Marshak wave test
##############################################################################

# Marshak - CPU
if (OCTOTIGER_WITH_GRIDDIM EQUAL 8)
  add_executable(marshak_accuracy accuracy.cpp)
  target_link_libraries(marshak_accuracy PRIVATE Silo::silo)
  add_test(NAME test_problems.cpu.marshak
    COMMAND octotiger
      --config_file=${PROJECT_SOURCE_DIR}/test_problems/marshak/marshak.ini)
  add_test(NAME test_problems.cpu.marshak.diff
    COMMAND ${Silo_BROWSER} -e diff -q -x 1.0 -R 1.0e-12 -E "idle_rate,locality,/_hdf5libinfo,/_silolibinfo"
       "${OCTOTIGER_TESTDATA_DIR}/marshak.silo" ${PROJECT_BINARY_DIR}/test_problems/marshak/final.silo.data/0.silo)
  add_test(NAME test_problems.cpu.marshak.accuracy
    COMMAND marshak_accuracy final.silo.data/0.silo analytic.silo.data/0.silo)

  set_tests_properties(test_problems.cpu.marshak PROPERTIES
    FIXTURES_SETUP test_problems.cpu.marshak)
  set_tests_properties(test_problems.cpu.marshak.diff PROPERTIES
    FIXTURES_REQUIRED test_problems.cpu.marshak
    FAIL_REGULAR_EXPRESSION ${OCTOTIGER_SILODIFF_FAIL_PATTERN})
  set_tests_properties(test_problems.cpu.marshak.accuracy PROPERTIES
    FIXTURES_REQUIRED test_problems.cpu.marshak)
endif()

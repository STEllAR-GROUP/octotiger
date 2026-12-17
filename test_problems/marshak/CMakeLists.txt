# Copyright (c) 2019 AUTHORS
#
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

##############################################################################
# Marshak wave test
##############################################################################

separate_arguments(marshak_arch_options NATIVE_COMMAND "${OCTOTIGER_ARCH_FLAG}")
set(marshak_cases boundary transport implicit units)
# The two-stage local stencil test samples a cell with three interior neighbors on each side.
if (OCTOTIGER_WITH_GRIDDIM GREATER_EQUAL 8)
  list(APPEND marshak_cases imex)
endif()
foreach(case IN LISTS marshak_cases)
  add_hpx_executable(marshak_${case}_test
    DEPENDENCIES optionslib hydrolib octolib
    SOURCES ${case}.cpp)
  list(APPEND marshak_targets marshak_${case}_test)
  target_compile_options(marshak_${case}_test PRIVATE ${marshak_arch_options})
  add_test(NAME test_problems.cpu.marshak.${case}
    COMMAND marshak_${case}_test --hpx:threads=1)
  set_tests_properties(test_problems.cpu.marshak.${case} PROPERTIES
    TIMEOUT 30 LABELS "cpu;radiation")
endforeach()

add_hpx_executable(marshak_kernels_test
  DEPENDENCIES optionslib hydrolib octolib SOURCES kernels.cpp)
target_compile_options(marshak_kernels_test PRIVATE ${marshak_arch_options})
list(APPEND marshak_targets marshak_kernels_test)
function(check_m1_kernels backend label)
  set(cases kernels implicit transport)
  if(TARGET marshak_imex_test)
    list(APPEND cases imex)
  endif()
  foreach(case IN LISTS cases)
    set(test test_problems.${label}.radiation.${backend}.${case})
    add_test(NAME ${test} COMMAND marshak_${case}_test --hpx:threads=1 ${backend})
    set_tests_properties(${test} PROPERTIES TIMEOUT 60 LABELS "${label};radiation")
    if(backend STREQUAL "cuda")
      set_tests_properties(${test} PROPERTIES RESOURCE_LOCK gpu)
    endif()
  endforeach()
endfunction()
check_m1_kernels(simd cpu)
if(OCTOTIGER_WITH_RADIATION_CUDA)
  check_m1_kernels(cuda gpu)
endif()

add_executable(radiation_fields_check check_fields.cpp)
target_link_libraries(radiation_fields_check PRIVATE Silo::silo)
add_custom_target(radiation_tests DEPENDS octotiger radiation_fields_check
  ${marshak_targets})

function(check_radiation_fields case level)
  set(directory "${CMAKE_CURRENT_BINARY_DIR}/${case}_${level}")
  file(MAKE_DIRECTORY "${directory}")
  add_test(NAME test_problems.cpu.radiation.${case}_${level}
    COMMAND ${CMAKE_COMMAND} -DOCTOTIGER=$<TARGET_FILE:octotiger>
      -DCHECKER=$<TARGET_FILE:radiation_fields_check> -DLEVEL=${level} -DCASE=${case}
      -P ${CMAKE_CURRENT_SOURCE_DIR}/fields.cmake)
  set_tests_properties(test_problems.cpu.radiation.${case}_${level} PROPERTIES
    WORKING_DIRECTORY "${directory}" PROCESSORS 2 TIMEOUT 200 LABELS "cpu;radiation")
endfunction()
check_radiation_fields(restart 0)
check_radiation_fields(restart 1)
check_radiation_fields(analytic 0)

function(check_radiation_run name)
  set(directory "${CMAKE_CURRENT_BINARY_DIR}/${name}")
  file(MAKE_DIRECTORY "${directory}")
  add_test(NAME test_problems.cpu.radiation.${name}
    COMMAND octotiger --hpx:threads=2 --hpx:bind=none
      --stop_time=0.01 --min_level=0 --max_level=0 --disable_output=on
      --disable_diagnostics=on ${ARGN})
  set_tests_properties(test_problems.cpu.radiation.${name} PROPERTIES
    WORKING_DIRECTORY "${directory}" PROCESSORS 2 TIMEOUT 120 LABELS "cpu;radiation"
    PASS_REGULAR_EXPRESSION "TS [0-9]+:: t: 1[.]000000e-02,")
endfunction()
check_radiation_run(coupled --problem=radiation_test --radiation=on --gravity=off)
foreach(factor 2 4)
  check_radiation_run(retard_${factor} --config_file=${CMAKE_CURRENT_SOURCE_DIR}/marshak.ini
    --clight_retard=${factor})
endforeach()

# Marshak - CPU
if (OCTOTIGER_WITH_GRIDDIM EQUAL 8)
  # A single block reproduces the failure at the first boundary time of 0.002.
  file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/short")
  add_test(NAME test_problems.cpu.marshak.short
    COMMAND octotiger --hpx:threads=2 --hpx:bind=none
      --config_file=${CMAKE_CURRENT_SOURCE_DIR}/marshak.ini
      --stop_time=0.01 --min_level=0 --max_level=0 --disable_output=on)
  set_tests_properties(test_problems.cpu.marshak.short PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/short"
    PASS_REGULAR_EXPRESSION "TS [0-9]+:: t: 1[.]000000e-02,"
    PROCESSORS 2 TIMEOUT 120 LABELS "cpu;radiation")

  add_test(NAME test_problems.cpu.marshak
    COMMAND octotiger --hpx:threads=4 --hpx:bind=none
      --config_file=${PROJECT_SOURCE_DIR}/test_problems/marshak/marshak.ini)
  # The external SILO predates the corrected M1 speeds, stage times and
  # initialization. Check the four evolved profiles separately at the same tolerance.
  add_executable(marshak_profile_test profile.cpp)
  target_link_libraries(marshak_profile_test PRIVATE Silo::silo)
  add_dependencies(radiation_tests marshak_profile_test)
  add_test(NAME test_problems.cpu.marshak.diff.profile
    COMMAND marshak_profile_test ${CMAKE_CURRENT_SOURCE_DIR}/profile.dat
      ${CMAKE_CURRENT_BINARY_DIR}/final.silo.data/0.silo)
  set_tests_properties(test_problems.cpu.marshak.diff.profile PROPERTIES
    FIXTURES_REQUIRED test_problems.cpu.marshak
    FIXTURES_SETUP test_problems.cpu.marshak.profile)
  add_test(NAME test_problems.cpu.marshak.diff
    COMMAND ${Silo_BROWSER} -e diff -q -x 1.0 -R 1.0e-12 -E "idle_rate,locality,/_hdf5libinfo,/_silolibinfo,lx,ly,lz,wx,wy,wz,er,fx,egas,tau"
       "${OCTOTIGER_TESTDATA_DIR}/marshak.silo" ${PROJECT_BINARY_DIR}/test_problems/marshak/final.silo.data/0.silo)

  set_tests_properties(test_problems.cpu.marshak PROPERTIES
    PROCESSORS 4 FIXTURES_SETUP test_problems.cpu.marshak)
  set_tests_properties(test_problems.cpu.marshak.diff PROPERTIES
    FIXTURES_REQUIRED "test_problems.cpu.marshak;test_problems.cpu.marshak.profile"
    FAIL_REGULAR_EXPRESSION ${OCTOTIGER_SILODIFF_FAIL_PATTERN})
endif()

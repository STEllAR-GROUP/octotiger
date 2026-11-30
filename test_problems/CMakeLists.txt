# Copyright (c) 2019 AUTHORS
#
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

add_subdirectory(eos)
add_subdirectory(fmm)

separate_arguments(helmholtz_arch_options NATIVE_COMMAND "${OCTOTIGER_ARCH_FLAG}")
foreach(check IN ITEMS eos hydro radiation)
  set(target helmholtz_${check}_test)
  add_executable(${target} helmholtz/${check}.cpp)
  add_test(NAME test_problems.cpu.helmholtz_${check} COMMAND ${target})
  set_tests_properties(test_problems.cpu.helmholtz_${check} PROPERTIES PROCESSORS 1 LABELS eos)
endforeach()

add_executable(helmholtz_planar helmholtz/planar/driver.cpp)
foreach(target IN ITEMS helmholtz_eos_test helmholtz_hydro_test helmholtz_radiation_test helmholtz_planar)
  target_link_libraries(${target} PRIVATE octolib optionslib)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_libraries(${target} PRIVATE "-Wl,--push-state,--no-as-needed" hydrolib "-Wl,--pop-state")
  endif()
  target_compile_options(${target} PRIVATE ${helmholtz_arch_options})
endforeach()

find_package(Python3 3.10 QUIET COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
  add_test(NAME test_problems.cpu.helmholtz_planar
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/helmholtz/planar/check.py"
      $<TARGET_FILE:helmholtz_planar> "${CMAKE_CURRENT_BINARY_DIR}/helmholtz_planar_quick.json" --quick)
  set_tests_properties(test_problems.cpu.helmholtz_planar PROPERTIES PROCESSORS 1 LABELS eos)
  execute_process(COMMAND ${CMAKE_COMMAND} -E env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    "${Python3_EXECUTABLE}" -c "import numpy" RESULT_VARIABLE helmholtz_numpy
    OUTPUT_QUIET ERROR_QUIET TIMEOUT 15)
  if(helmholtz_numpy EQUAL 0 AND OCTOTIGER_WITH_GRIDDIM EQUAL 8
      AND Silo_LIBRARY MATCHES "[.](so([.][0-9]+)*|dylib|dll)$")
    add_test(NAME test_problems.cpu.helmholtz_full_slice
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/helmholtz/full_slice.py"
        $<TARGET_FILE:octotiger> $<TARGET_FILE:helmholtz_planar> --silo-library "${Silo_LIBRARY}")
    add_test(NAME test_problems.cpu.helmholtz_spherical_smoke
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/helmholtz/stars/smoke.py"
        $<TARGET_FILE:octotiger> --silo-library "${Silo_LIBRARY}")
    set_tests_properties(test_problems.cpu.helmholtz_full_slice test_problems.cpu.helmholtz_spherical_smoke
      PROPERTIES PROCESSORS 1 LABELS eos
      ENVIRONMENT "OPENBLAS_NUM_THREADS=1;OMP_NUM_THREADS=1;PYTHONDONTWRITEBYTECODE=1")
  endif()
endif()

# Reject field differences and mismatched meshes/object inventories.
set(OCTOTIGER_SILODIFF_FAIL_PATTERN "[.]vals|appears only in file")

# Allow reference data to be maintained in an independent checkout.
set(OCTOTIGER_TESTDATA_DIR "${PROJECT_SOURCE_DIR}/octotiger-testdata" CACHE PATH
    "Directory containing Octo-Tiger reference test data")

if (EXISTS "${OCTOTIGER_TESTDATA_DIR}/sphere.silo" AND IS_DIRECTORY "${OCTOTIGER_TESTDATA_DIR}")
    if (OCTOTIGER_WITH_BLAST_TEST)
        add_subdirectory(blast)
    endif()
    # add_subdirectory(marshak)
    add_subdirectory(rotating_star)
    add_subdirectory(sod)
    add_subdirectory(sphere)
    add_subdirectory(star)
    add_subdirectory(wd_equilibrium)
else()
  message(FATAL_ERROR "Could not find directory containing the test reference files (tested with sphere.silo)! "
   "Is the submodule initialized? To fix check out all submodules (run <git submodule update --init --recursive> within the octotiger directory) "
   "or set OCTOTIGER_TESTDATA_DIR to an independent checkout, or compile with OCTOTIGER_WITH_TESTS=OFF")
endif()

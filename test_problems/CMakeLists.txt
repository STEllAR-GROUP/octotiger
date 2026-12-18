# Copyright (c) 2019 AUTHORS
#
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

add_subdirectory(eos)
add_subdirectory(fmm)
add_subdirectory(silo_ghosts)

add_hpx_executable(unitiger_boundaries_test
    DEPENDENCIES Silo::silo hydrolib octolib
    SOURCES unitiger_boundaries.cpp)
add_test(NAME tests.unitiger.boundaries COMMAND unitiger_boundaries_test)

find_package(Python3 QUIET COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    set(unitiger_problems kepler sod contact kh)
    if(OCTOTIGER_WITH_BLAST_TEST)
        list(APPEND unitiger_problems blast)
    endif()
    foreach(problem IN LISTS unitiger_problems)
        add_test(NAME "tests.unitiger.${problem}"
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/unitiger.py"
                "$<TARGET_FILE:unitiger>" "${problem}")
        set_tests_properties("tests.unitiger.${problem}" PROPERTIES TIMEOUT 120)
    endforeach()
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

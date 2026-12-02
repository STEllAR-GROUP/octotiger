# Copyright (c) 2019 AUTHORS
#
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

add_subdirectory(eos)
add_subdirectory(fmm)

add_hpx_executable(production_weno_flux_test DEPENDENCIES hydrolib octolib SOURCES production_weno_flux.cpp production_weno_halo.cpp)
foreach(method weno1 weno2 weno3 weno4)
    add_test(NAME tests.production.flux.${method} COMMAND production_weno_flux_test --scheme=${method})
    set_tests_properties(tests.production.flux.${method} PROPERTIES PROCESSORS 1 TIMEOUT 120)
endforeach()
add_test(NAME tests.production.flux.hllc_shock COMMAND production_weno_flux_test --scheme=weno3 --check-shock)

add_executable(production_mms_norms_test production_mms_norms.cpp)
target_include_directories(production_mms_norms_test PRIVATE "${PROJECT_SOURCE_DIR}")
add_test(NAME tests.production.amr.mms_norms COMMAND production_mms_norms_test)

add_executable(weno_transfer_plan_test weno_transfer_plan.cpp)
target_include_directories(weno_transfer_plan_test PRIVATE "${PROJECT_SOURCE_DIR}")
add_test(NAME tests.production.weno_transfer_plan COMMAND weno_transfer_plan_test)

set(amr_diagnostic_dir "${CMAKE_CURRENT_BINARY_DIR}/amr/weno2")
file(MAKE_DIRECTORY "${amr_diagnostic_dir}")
add_test(NAME tests.production.amr.interface_diagnostic COMMAND octotiger --problem=amr_test
    --reconstruct=weno2 --gravity=off --disable_output=on --min_level=1 --max_level=3 --hpx:threads=1)
set_tests_properties(tests.production.amr.interface_diagnostic PROPERTIES
    WORKING_DIRECTORY "${amr_diagnostic_dir}" TIMEOUT 120
    PASS_REGULAR_EXPRESSION "AMR Error: 0[.]0+e[+]00 [1-9][.][0-9]+e[+-][0-9]+ 0[.]0+e[+]00")

foreach(method weno1 weno2)
    add_test(NAME tests.production.halo.shock.${method} COMMAND production_weno_flux_test --check-shock --scheme=${method})
endforeach()

add_executable(production_weno_contact_test production_weno_contact.cpp)
target_link_libraries(production_weno_contact_test PRIVATE Silo::silo hydrolib octolib)
add_test(NAME tests.production.amr.smooth_contact COMMAND production_weno_contact_test)
set_tests_properties(tests.production.amr.smooth_contact PROPERTIES PROCESSORS 1 TIMEOUT 120)

add_executable(weno_trace_exchange_test weno_trace_exchange.cpp)
target_link_libraries(weno_trace_exchange_test PRIVATE Silo::silo hydrolib octolib)
add_test(NAME tests.production.weno.trace_exchange COMMAND weno_trace_exchange_test)

add_executable(unitiger_weno_test unitiger_weno.cpp)
target_link_libraries(unitiger_weno_test PRIVATE Silo::silo hydrolib octolib)
add_test(NAME tests.unitiger.weno3 COMMAND unitiger_weno_test)

add_executable(unitiger_riemann_test unitiger_riemann.cpp)
target_link_libraries(unitiger_riemann_test PRIVATE Silo::silo hydrolib octolib)
add_test(NAME tests.unitiger.riemann_flux COMMAND unitiger_riemann_test)

add_executable(unitiger_carbuncle_test
    unitiger_carbuncle.cpp ${PROJECT_SOURCE_DIR}/src/unitiger/carbuncle.cpp)
target_link_libraries(unitiger_carbuncle_test PRIVATE Silo::silo hydrolib octolib)
add_test(NAME tests.unitiger.carbuncle_regression COMMAND unitiger_carbuncle_test)

add_executable(unitiger_sod_reference_test sod_convergence.cpp)
target_link_libraries(unitiger_sod_reference_test PRIVATE Boost::boost)
target_include_directories(unitiger_sod_reference_test PRIVATE "${PROJECT_SOURCE_DIR}")
add_test(NAME tests.unitiger.sod_reference COMMAND unitiger_sod_reference_test)

add_executable(unitiger_mms_profile_test
    unitiger_mms.cpp)
target_include_directories(unitiger_mms_profile_test PRIVATE "${PROJECT_SOURCE_DIR}")
target_link_libraries(unitiger_mms_profile_test PRIVATE octolib FFTW3::fftw3)
add_test(NAME tests.unitiger.mms_profile COMMAND unitiger_mms_profile_test)
set_tests_properties(tests.unitiger.mms_profile PROPERTIES TIMEOUT 120)

find_package(Python3 QUIET COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(NAME tests.production.rk.single_block
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/production_rk.py" $<TARGET_FILE:octotiger>)
    set_tests_properties(tests.production.rk.single_block PROPERTIES PROCESSORS 1 TIMEOUT 90)
    add_test(NAME tests.unitiger.simd-selection
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/unitiger.py"
            "$<TARGET_FILE:unitiger>" simd-selection "${Silo_BROWSER}")
    set_tests_properties(tests.unitiger.simd-selection PROPERTIES TIMEOUT 120)
    set(unitiger_problems kepler sod contact kh carbuncle sod-convergence contact-discontinuity contact-wave)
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

# Copyright (c) 2019 AUTHORS
#
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# *.diff tests fail when the output contains any .vals
set(OCTOTIGER_SILODIFF_FAIL_PATTERN ".vals")

add_executable(fmm_quartic_test fmm_quartic_test.cpp)
target_include_directories(fmm_quartic_test PRIVATE ${PROJECT_SOURCE_DIR})
target_compile_features(fmm_quartic_test PRIVATE cxx_std_17)
add_test(NAME fmm.quartic_translation COMMAND fmm_quartic_test)

add_executable(fmm_field_test fmm_field_test.cpp)
target_include_directories(fmm_field_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(fmm_field_test PRIVATE HPX::hpx Boost::boost)
add_test(NAME fmm.field_archive COMMAND fmm_field_test)

add_executable(fmm_amr_gravity_test fmm_amr_gravity_test.cpp)
target_link_libraries(fmm_amr_gravity_test PRIVATE octolib)
add_test(NAME fmm.amr_gravity_pairs COMMAND fmm_amr_gravity_test 0.5)
add_test(NAME fmm.amr_gravity_pairs_theta_min COMMAND fmm_amr_gravity_test ${OCTOTIGER_THETA_MINIMUM})

add_executable(fmm_stf_kernel_test fmm_stf_kernel_test.cpp)
target_link_libraries(fmm_stf_kernel_test PRIVATE octolib)
add_test(NAME fmm.stf_kernel COMMAND fmm_stf_kernel_test)

# Offline all-pairs reference for the n=1.5 STAR comparison.
add_executable(polytrope_gravity_comparison EXCLUDE_FROM_ALL star/compare_gravity.cpp)
target_compile_features(polytrope_gravity_comparison PRIVATE cxx_std_17)
target_link_libraries(polytrope_gravity_comparison PRIVATE Silo::silo)
find_package(OpenMP QUIET COMPONENTS CXX)
if(OpenMP_CXX_FOUND)
  target_link_libraries(polytrope_gravity_comparison PRIVATE OpenMP::OpenMP_CXX)
endif()

add_executable(gravity_stf_test gravity_stf_test.cpp)
target_link_libraries(gravity_stf_test PRIVATE Silo::silo)
add_test(NAME fmm.stf_force_and_torque COMMAND ${CMAKE_COMMAND}
  -DSOLVER=$<TARGET_FILE:octotiger> -DCHECKER=$<TARGET_FILE:gravity_stf_test>
  -DGRID_DIM=${OCTOTIGER_WITH_GRIDDIM} -P ${CMAKE_CURRENT_SOURCE_DIR}/gravity_stf_test.cmake)
add_test(NAME fmm.quartic_force_and_torque COMMAND ${CMAKE_COMMAND}
  -DSOLVER=$<TARGET_FILE:octotiger> -DCHECKER=$<TARGET_FILE:gravity_stf_test>
  -DGRID_DIM=${OCTOTIGER_WITH_GRIDDIM} -DDEGREE=4 -P ${CMAKE_CURRENT_SOURCE_DIR}/gravity_stf_test.cmake)
add_test(NAME fmm.quintic_force_and_torque COMMAND ${CMAKE_COMMAND}
  -DSOLVER=$<TARGET_FILE:octotiger> -DCHECKER=$<TARGET_FILE:gravity_stf_test>
  -DGRID_DIM=${OCTOTIGER_WITH_GRIDDIM} -DDEGREE=5 -P ${CMAKE_CURRENT_SOURCE_DIR}/gravity_stf_test.cmake)
set_tests_properties(fmm.stf_force_and_torque fmm.quartic_force_and_torque fmm.quintic_force_and_torque PROPERTIES PROCESSORS 2)

# The eight-cell source and its coarse target use the level-3 mesh coordinates for INX=8.
if(OCTOTIGER_WITH_GRIDDIM EQUAL 8)
  add_test(NAME fmm.amr_gravity_probe COMMAND ${CMAKE_COMMAND}
    -DSOLVER=$<TARGET_FILE:octotiger> -DCHECKER=$<TARGET_FILE:gravity_stf_test>
    -DAMR_PROBE=ON -P ${CMAKE_CURRENT_SOURCE_DIR}/gravity_stf_test.cmake)
  set_tests_properties(fmm.amr_gravity_probe PROPERTIES PROCESSORS 2)
endif()

# Check whether testdata submodule is initialized by checking if the sphere file is in there
if (EXISTS ${PROJECT_SOURCE_DIR}/octotiger-testdata/sphere.silo AND IS_DIRECTORY ${PROJECT_SOURCE_DIR}/octotiger-testdata/)
    if (OCTOTIGER_WITH_BLAST_TEST)
        add_subdirectory(blast)
    endif()
    add_subdirectory(marshak)
    add_subdirectory(rotating_star)
    add_subdirectory(sod)
    add_subdirectory(sphere)
    add_subdirectory(star)
else()
  message(FATAL_ERROR "Could not find directory containing the test reference files (tested with sphere.silo)! "
   "Is the submodule initialized? To fix check out all submodules (run <git submodule update --init --recursive> within the octotiger directory) "
   "or compile with OCTOTIGER_WITH_TESTS=OFF")
endif()

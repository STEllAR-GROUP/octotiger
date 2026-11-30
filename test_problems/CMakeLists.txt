# Copyright (c) 2019 AUTHORS
#
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

include(DownloadTestReference)

# *.diff tests fail when the output contains any .vals
set(OCTOTIGER_SILODIFF_FAIL_PATTERN ".vals")

add_executable(helmholtz_eos_test helmholtz/eos.cpp)
target_link_libraries(helmholtz_eos_test PRIVATE octolib)
add_test(NAME test_problems.cpu.helmholtz_eos COMMAND helmholtz_eos_test)
set_tests_properties(test_problems.cpu.helmholtz_eos PROPERTIES WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")

if (OCTOTIGER_WITH_BLAST_TEST)
    add_subdirectory(blast)
endif()
add_subdirectory(marshak)
add_subdirectory(rotating_star)
add_subdirectory(sod)
add_subdirectory(sphere)

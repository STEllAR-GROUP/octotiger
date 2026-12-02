# Copyright (c) 2026 AUTHORS
#
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

add_hpx_executable(wdeos_sound_speed_test
  DEPENDENCIES octolib
  SOURCES wdeos_sound_speed.cpp)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_link_libraries(wdeos_sound_speed_test PRIVATE
    "-Wl,--push-state,--no-as-needed" hydrolib "-Wl,--pop-state")
endif()

# Match the instruction set selected for the production SIMD kernels.
separate_arguments(wdeos_arch_options NATIVE_COMMAND "${OCTOTIGER_ARCH_FLAG}")
target_compile_options(wdeos_sound_speed_test PRIVATE ${wdeos_arch_options})
add_test(NAME wdeos_sound_speed COMMAND wdeos_sound_speed_test)
set_tests_properties(wdeos_sound_speed PROPERTIES PROCESSORS 1 TIMEOUT 120 LABELS eos)

add_executable(unitiger_exact_eos_test exact_riemann.cpp)
target_include_directories(unitiger_exact_eos_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(unitiger_exact_eos_test PRIVATE Boost::boost)
add_test(NAME tests.unitiger.exact_general_eos COMMAND unitiger_exact_eos_test)
set_tests_properties(tests.unitiger.exact_general_eos PROPERTIES TIMEOUT 120 LABELS eos)

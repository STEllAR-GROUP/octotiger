# Copyright (c) 2026 AUTHORS
#
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

add_hpx_executable(wdeos_sound_speed_test
  DEPENDENCIES octolib
  SOURCES wdeos_sound_speed.cpp)

if(TARGET octotiger_wd_asinh)
  # Evaluate the cancellation-sensitive scalar checks in the same order as the initializer.
  octotiger_require_strict_fp(wdeos_sound_speed.cpp)
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  get_filename_component(wdeos_cxx_driver "${CMAKE_CXX_COMPILER}" NAME)
  if(wdeos_cxx_driver STREQUAL "nvcc_wrapper")
    target_link_options(wdeos_sound_speed_test PRIVATE
      "SHELL:-Xcompiler -Xlinker,--no-as-needed")
    target_link_libraries(wdeos_sound_speed_test PRIVATE hydrolib)
  else()
    target_link_libraries(wdeos_sound_speed_test PRIVATE
      "-Wl,--push-state,--no-as-needed" hydrolib "-Wl,--pop-state")
  endif()
endif()

# Match the instruction set selected for the production SIMD kernels.
separate_arguments(wdeos_arch_options NATIVE_COMMAND "${OCTOTIGER_ARCH_FLAG}")
target_compile_options(wdeos_sound_speed_test PRIVATE ${wdeos_arch_options})
add_test(NAME wdeos_sound_speed COMMAND wdeos_sound_speed_test)
set_tests_properties(wdeos_sound_speed PROPERTIES PROCESSORS 1 TIMEOUT 120 LABELS eos)

# Copyright (c) 2026 AUTHORS
# Distributed under the Boost Software License, Version 1.0.

add_hpx_executable(radiation_moments_test DEPENDENCIES octolib SOURCES moments.cpp)
separate_arguments(radiation_arch_options NATIVE_COMMAND "${OCTOTIGER_ARCH_FLAG}")
target_compile_options(radiation_moments_test PRIVATE ${radiation_arch_options})
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # Keep the shared library's Kokkos globals alive through process teardown.
  get_filename_component(radiation_cxx_driver "${CMAKE_CXX_COMPILER}" NAME)
  if(radiation_cxx_driver STREQUAL "nvcc_wrapper")
    target_link_options(radiation_moments_test PRIVATE "SHELL:-Xcompiler -Xlinker,--no-as-needed")
    target_link_libraries(radiation_moments_test PRIVATE hydrolib)
  else()
    target_link_libraries(radiation_moments_test PRIVATE
      "-Wl,--push-state,--no-as-needed" hydrolib "-Wl,--pop-state")
  endif()
endif()
add_test(NAME radiation.moments COMMAND radiation_moments_test)
set_tests_properties(radiation.moments PROPERTIES PROCESSORS 1 TIMEOUT 120 LABELS radiation)

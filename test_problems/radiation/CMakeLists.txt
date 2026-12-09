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

if(OCTOTIGER_WITH_MULTIGRID_GRAVITY AND OCTOTIGER_WITH_GRIDDIM EQUAL 8)
  add_executable(radiation_hanawa_fields hanawa_fields.cpp)
  target_link_libraries(radiation_hanawa_fields PRIVATE Silo::silo)
  set(coupled_dir "${CMAKE_CURRENT_BINARY_DIR}/hanawa_rk4")
  file(MAKE_DIRECTORY "${coupled_dir}")
  add_test(NAME radiation.hanawa_rk4 COMMAND octotiger
    --hpx:threads=2 --hpx:bind=none --problem=HYDRO_MMS --hydro_reconstruction=ppm4
    --gravity=hanawa_mullen --radiation=on --rad_implicit=on --clight_rsla=100
    --unigrid=on --min_level=1 --max_level=1 --n_species=1 --silo_num_groups=1
    --stop_time=0.008 --hard_dt=0.002 --disable_diagnostics=on)
  add_test(NAME radiation.hanawa_rk4.fields COMMAND radiation_hanawa_fields)
  set_tests_properties(radiation.hanawa_rk4 PROPERTIES PROCESSORS 2 FIXTURES_SETUP radiation.hanawa_rk4)
  set_tests_properties(radiation.hanawa_rk4.fields PROPERTIES FIXTURES_REQUIRED radiation.hanawa_rk4)
  set_tests_properties(radiation.hanawa_rk4 radiation.hanawa_rk4.fields PROPERTIES
    WORKING_DIRECTORY "${coupled_dir}" TIMEOUT 120 LABELS "radiation;hydro;gravity")
endif()

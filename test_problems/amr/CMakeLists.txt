# Distributed under the Boost Software License, Version 1.0.

add_hpx_executable(amr_boundary_test
  DEPENDENCIES octolib
  SOURCES main.cpp geometry.cpp radiation.cpp synchronization.cpp)
separate_arguments(amr_arch_options NATIVE_COMMAND "${OCTOTIGER_ARCH_FLAG}")
target_compile_options(amr_boundary_test PRIVATE ${amr_arch_options})
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_link_libraries(amr_boundary_test PRIVATE
    "-Wl,--push-state,--no-as-needed" hydrolib "-Wl,--pop-state")
endif()

foreach(case IN ITEMS geometry energy_local energy_packed radiation migration synchronization options)
  add_test(NAME amr.${case} COMMAND amr_boundary_test --hpx:threads=4 ${case})
  set_tests_properties(amr.${case} PROPERTIES PROCESSORS 4 TIMEOUT 60 LABELS amr)
endforeach()

# Exercise the shipped configuration and require a nonempty analytic sample.
if(OCTOTIGER_WITH_GRIDDIM EQUAL 8)
  add_test(NAME amr.analytic COMMAND octotiger --hpx:threads=4
    --config_file=${CMAKE_CURRENT_SOURCE_DIR}/amr.ini --disable_output=true)
  set_tests_properties(amr.analytic PROPERTIES PROCESSORS 4 TIMEOUT 120 LABELS amr
    PASS_REGULAR_EXPRESSION "AMR Error: 0[.]0+e[+]00 [1-9][.][0-9]+e[-+][0-9]+ 0[.]0+e[+]00")
endif()

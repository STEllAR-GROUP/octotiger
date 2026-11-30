# Copyright (c) 2026 AUTHORS
# Distributed under the Boost Software License, Version 1.0.

find_package(Python3 QUIET COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
  add_executable(hydro_checkpoint_fixture checkpoint_fixture.cpp)
  target_link_libraries(hydro_checkpoint_fixture PRIVATE Silo::silo)
  add_test(NAME hydro.retired_angular_momentum_checkpoint
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/checkpoint.py
      $<TARGET_FILE:octotiger> $<TARGET_FILE:hydro_checkpoint_fixture>)
  set_tests_properties(hydro.retired_angular_momentum_checkpoint PROPERTIES
    PROCESSORS 1 TIMEOUT 180 LABELS "hydro;restart"
    ENVIRONMENT "HPX_USE_GUARD_PAGES=0;OMP_NUM_THREADS=1")
endif()

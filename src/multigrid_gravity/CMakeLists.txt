cmake_minimum_required(VERSION 3.14.2)

# The MPI solver can also be configured independently of the HPX application.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(octotiger_multigrid_gravity LANGUAGES CXX)
  set(OCTOTIGER_WITH_GRIDDIM 8 CACHE STRING "Interior cells per block edge")
  option(OCTOTIGER_WITH_TESTS "Build the multigrid gravity regression tests" ON)
  if(OCTOTIGER_WITH_TESTS)
    enable_testing()
  endif()
endif()

find_package(MPI REQUIRED COMPONENTS CXX)
get_filename_component(octotiger_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
add_library(octotiger_multigrid_gravity
  comm.cpp
  oct_node/oct_node.cpp
  multigrid/multigrid.cpp
  multigrid/multigrid_static.cpp
  poisson/poisson.cpp
  solve.cpp)
target_compile_features(octotiger_multigrid_gravity PUBLIC cxx_std_17)
target_compile_definitions(octotiger_multigrid_gravity PRIVATE OCTOTIGER_GRIDDIM=${OCTOTIGER_WITH_GRIDDIM})
target_include_directories(octotiger_multigrid_gravity PUBLIC "${octotiger_root}")
target_link_libraries(octotiger_multigrid_gravity PUBLIC MPI::MPI_CXX)

set(multigrid_examples "${octotiger_root}/test_problems/multigrid_gravity")
add_executable(multigrid_gravity_sphere "${multigrid_examples}/sphere.cpp")
target_link_libraries(multigrid_gravity_sphere PRIVATE octotiger_multigrid_gravity)

if(OCTOTIGER_WITH_TESTS)
  add_executable(multigrid_gravity_test "${multigrid_examples}/regression.cpp")
  target_link_libraries(multigrid_gravity_test PRIVATE octotiger_multigrid_gravity)
  add_test(NAME multigrid_gravity_regression COMMAND multigrid_gravity_test)
  add_test(NAME multigrid_gravity_isolated_sphere COMMAND multigrid_gravity_sphere 2)
  if(MPIEXEC_EXECUTABLE AND MPIEXEC_MAX_NUMPROCS GREATER_EQUAL 2)
    add_test(NAME multigrid_gravity_mpi COMMAND "${MPIEXEC_EXECUTABLE}"
      "${MPIEXEC_NUMPROC_FLAG}" 2 ${MPIEXEC_PREFLAGS} $<TARGET_FILE:multigrid_gravity_test> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(multigrid_gravity_mpi PROPERTIES PROCESSORS 2 TIMEOUT 120)
  endif()
endif()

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
  multigrid/fourth_order.cpp
  multigrid/multigrid_static.cpp
  poisson/poisson.cpp
  solve.cpp)
target_compile_features(octotiger_multigrid_gravity PUBLIC cxx_std_17)
if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  # The native application embeds this archive in its shared HPX component.
  set_target_properties(octotiger_multigrid_gravity PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()
target_include_directories(octotiger_multigrid_gravity PUBLIC "${octotiger_root}")
target_link_libraries(octotiger_multigrid_gravity PUBLIC MPI::MPI_CXX)

set(multigrid_examples "${octotiger_root}/test_problems/multigrid_gravity")
add_executable(multigrid_gravity_hanawa_bench EXCLUDE_FROM_ALL "${multigrid_examples}/hanawa_bench.cpp")
target_compile_features(multigrid_gravity_hanawa_bench PRIVATE cxx_std_17)
target_include_directories(multigrid_gravity_hanawa_bench PRIVATE "${octotiger_root}")
target_compile_definitions(multigrid_gravity_hanawa_bench PRIVATE OCTOTIGER_MG_BENCHMARK)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|IntelLLVM")
  separate_arguments(mg_arch NATIVE_COMMAND "${OCTOTIGER_ARCH_FLAG}")
  set_source_files_properties(multigrid/hanawa_kernel.cpp multigrid/hanawa_kokkos.cpp
    PROPERTIES COMPILE_OPTIONS "-fopenmp-simd;${mg_arch}")
endif()
if(OCTOTIGER_WITH_KOKKOS AND OCTOTIGER_KOKKOS_SIMD_LIBRARY STREQUAL "KOKKOS")
  set(mg_kokkos_simd ON)
  set(mg_simd_extension "${OCTOTIGER_KOKKOS_SIMD_EXTENSION}")
  if(NOT mg_simd_extension OR mg_simd_extension STREQUAL "DISCOVER")
    set(mg_simd_extension AUTOMATIC_DISCOVERY)
  endif()
endif()
if(OCTOTIGER_WITH_CUDA OR OCTOTIGER_WITH_PAN_CUDA)
  enable_language(CUDA)
endif()
foreach(target IN ITEMS octotiger_multigrid_gravity multigrid_gravity_hanawa_bench)
  target_sources(${target} PRIVATE multigrid/hanawa_kernel.cpp)
  target_compile_definitions(${target} PRIVATE OCTOTIGER_GRIDDIM=${OCTOTIGER_WITH_GRIDDIM})
  if(mg_kokkos_simd)
    target_sources(${target} PRIVATE multigrid/hanawa_kokkos.cpp)
    target_include_directories(${target} PRIVATE "${kokkossimd_SOURCE_DIR}")
    target_compile_definitions(${target} PRIVATE
      "$<$<COMPILE_LANGUAGE:CXX>:OCTOTIGER_MG_KOKKOS_SIMD;OCTOTIGER_KOKKOS_SIMD_${mg_simd_extension}>")
  endif()
  if(OCTOTIGER_WITH_CUDA OR OCTOTIGER_WITH_PAN_CUDA)
    target_sources(${target} PRIVATE multigrid/hanawa_cuda.cu)
    target_compile_definitions(${target} PRIVATE OCTOTIGER_MG_CUDA)
    set_target_properties(${target} PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  endif()
endforeach()

add_executable(multigrid_gravity_sphere "${multigrid_examples}/sphere.cpp")
target_compile_definitions(multigrid_gravity_sphere PRIVATE OCTOTIGER_GRIDDIM=${OCTOTIGER_WITH_GRIDDIM})
target_link_libraries(multigrid_gravity_sphere PRIVATE octotiger_multigrid_gravity)

if(OCTOTIGER_WITH_TESTS)
  add_executable(multigrid_pan_ldg_test "${multigrid_examples}/pan_ldg.cpp"
    "${octotiger_root}/src/pan_ldg_octree.cpp" "${octotiger_root}/src/pan_exchange.cpp")
  target_link_libraries(multigrid_pan_ldg_test PRIVATE octotiger_multigrid_gravity)
  add_test(NAME multigrid_pan_ldg COMMAND multigrid_pan_ldg_test)
  if(TARGET unitiger_pan_dg AND (OCTOTIGER_WITH_CUDA OR OCTOTIGER_WITH_PAN_CUDA))
    target_link_libraries(multigrid_pan_ldg_test PRIVATE unitiger_pan_dg)
    target_compile_definitions(multigrid_pan_ldg_test PRIVATE OCTOTIGER_HAVE_PAN_CUDA)
    add_test(NAME multigrid_pan_ldg_cuda COMMAND multigrid_pan_ldg_test --cuda)
    set_tests_properties(multigrid_pan_ldg_cuda PROPERTIES LABELS "CUDA" RESOURCE_LOCK gravity_gpu)
  endif()
  add_executable(multigrid_pan_projection_test "${multigrid_examples}/pan_projection.cpp"
    "${octotiger_root}/src/pan_projection.cpp")
  target_link_libraries(multigrid_pan_projection_test PRIVATE octotiger_multigrid_gravity)
  add_test(NAME multigrid_pan_projection COMMAND multigrid_pan_projection_test)
  add_executable(multigrid_pan_isolated_test "${multigrid_examples}/pan_isolated.cpp"
    "${octotiger_root}/src/pan_isolated_boundary.cpp")
  target_link_libraries(multigrid_pan_isolated_test PRIVATE octotiger_multigrid_gravity)
  add_test(NAME multigrid_pan_isolated COMMAND multigrid_pan_isolated_test)
  add_executable(multigrid_pan_transfer_test "${multigrid_examples}/pan_transfer.cpp")
  target_link_libraries(multigrid_pan_transfer_test PRIVATE octotiger_multigrid_gravity)
  add_test(NAME multigrid_pan_transfer COMMAND multigrid_pan_transfer_test)
  add_executable(multigrid_pan_potential_test "${multigrid_examples}/pan_potential.cpp")
  target_compile_definitions(multigrid_pan_potential_test PRIVATE OCTOTIGER_GRIDDIM=${OCTOTIGER_WITH_GRIDDIM})
  target_link_libraries(multigrid_pan_potential_test PRIVATE octotiger_multigrid_gravity)
  add_test(NAME multigrid_pan_potential COMMAND multigrid_pan_potential_test)
  add_executable(multigrid_gravity_hanawa "${multigrid_examples}/hanawa.cpp")
  target_compile_definitions(multigrid_gravity_hanawa PRIVATE OCTOTIGER_GRIDDIM=${OCTOTIGER_WITH_GRIDDIM})
  target_link_libraries(multigrid_gravity_hanawa PRIVATE octotiger_multigrid_gravity)
  add_test(NAME multigrid_gravity_hanawa COMMAND multigrid_gravity_hanawa)
  if(OCTOTIGER_WITH_CUDA OR OCTOTIGER_WITH_PAN_CUDA)
    add_test(NAME multigrid_gravity_hanawa_cuda COMMAND multigrid_gravity_hanawa --cuda)
    set_tests_properties(multigrid_gravity_hanawa_cuda PROPERTIES LABELS "CUDA" RESOURCE_LOCK gravity_gpu)
  endif()
  add_executable(multigrid_gravity_polytrope_gradients "${multigrid_examples}/polytrope_gradients.cpp")
  target_compile_features(multigrid_gravity_polytrope_gradients PRIVATE cxx_std_17)
  add_test(NAME multigrid_gravity_polytrope_gradients COMMAND multigrid_gravity_polytrope_gradients 256)
  add_executable(multigrid_gravity_test "${multigrid_examples}/regression.cpp")
  target_compile_definitions(multigrid_gravity_test PRIVATE OCTOTIGER_GRIDDIM=${OCTOTIGER_WITH_GRIDDIM})
  target_link_libraries(multigrid_gravity_test PRIVATE octotiger_multigrid_gravity)
  add_test(NAME multigrid_gravity_regression COMMAND multigrid_gravity_test)
  add_test(NAME multigrid_gravity_isolated_sphere COMMAND multigrid_gravity_sphere 2)
  if(TARGET octolib)
    add_hpx_executable(multigrid_gravity_node_test DEPENDENCIES octolib
      SOURCES "${multigrid_examples}/node_grid.cpp" "${multigrid_examples}/coupled_step.cpp")
    separate_arguments(multigrid_arch_options NATIVE_COMMAND "${OCTOTIGER_ARCH_FLAG}")
    target_compile_options(multigrid_gravity_node_test PRIVATE ${multigrid_arch_options})
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
      target_link_libraries(multigrid_gravity_node_test PRIVATE
        "-Wl,--push-state,--no-as-needed" hydrolib "-Wl,--pop-state")
    endif()
    add_test(NAME multigrid_gravity_node COMMAND multigrid_gravity_node_test --hpx:threads=2)
    set_tests_properties(multigrid_gravity_node PROPERTIES PROCESSORS 2 TIMEOUT 120)
    if(HPX_WITH_PARCELPORT_MPI AND MPIEXEC_EXECUTABLE AND MPIEXEC_MAX_NUMPROCS GREATER_EQUAL 2)
      add_test(NAME multigrid_gravity_node_mpi COMMAND "${MPIEXEC_EXECUTABLE}"
        "${MPIEXEC_NUMPROC_FLAG}" 2 ${MPIEXEC_PREFLAGS} $<TARGET_FILE:multigrid_gravity_node_test>
        ${MPIEXEC_POSTFLAGS} --hpx:localities=2 --hpx:threads=2 --hpx:bind=none --hpx:ini=hpx.parcel.mpi.enable!=1)
      set_tests_properties(multigrid_gravity_node_mpi PROPERTIES PROCESSORS 4 TIMEOUT 120)
    endif()
  endif()
  if(MPIEXEC_EXECUTABLE AND MPIEXEC_MAX_NUMPROCS GREATER_EQUAL 2)
    add_test(NAME multigrid_pan_ldg_mpi COMMAND "${MPIEXEC_EXECUTABLE}"
      "${MPIEXEC_NUMPROC_FLAG}" 2 ${MPIEXEC_PREFLAGS} $<TARGET_FILE:multigrid_pan_ldg_test> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(multigrid_pan_ldg_mpi PROPERTIES PROCESSORS 2)
    add_test(NAME multigrid_gravity_hanawa_mpi COMMAND "${MPIEXEC_EXECUTABLE}"
      "${MPIEXEC_NUMPROC_FLAG}" 2 ${MPIEXEC_PREFLAGS} $<TARGET_FILE:multigrid_gravity_hanawa> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(multigrid_gravity_hanawa_mpi PROPERTIES PROCESSORS 2)
    add_test(NAME multigrid_gravity_mpi COMMAND "${MPIEXEC_EXECUTABLE}"
      "${MPIEXEC_NUMPROC_FLAG}" 2 ${MPIEXEC_PREFLAGS} $<TARGET_FILE:multigrid_gravity_test> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(multigrid_gravity_mpi PROPERTIES PROCESSORS 2 TIMEOUT 120)
    if(OCTOTIGER_WITH_GRIDDIM EQUAL 8)
      set(sphere_ranks 8)
      if(MPIEXEC_MAX_NUMPROCS LESS sphere_ranks)
        set(sphere_ranks ${MPIEXEC_MAX_NUMPROCS})
      endif()
      add_test(NAME multigrid_gravity_hanawa_order COMMAND "${MPIEXEC_EXECUTABLE}"
        "${MPIEXEC_NUMPROC_FLAG}" ${sphere_ranks} ${MPIEXEC_PREFLAGS}
        $<TARGET_FILE:multigrid_gravity_sphere> ${MPIEXEC_POSTFLAGS} --hanawa_mullen --polytrope=3 --check-order)
      set_tests_properties(multigrid_gravity_hanawa_order PROPERTIES PROCESSORS ${sphere_ranks})
      add_test(NAME multigrid_gravity_sphere_order COMMAND "${MPIEXEC_EXECUTABLE}"
        "${MPIEXEC_NUMPROC_FLAG}" ${sphere_ranks} ${MPIEXEC_PREFLAGS}
        $<TARGET_FILE:multigrid_gravity_sphere> ${MPIEXEC_POSTFLAGS} --check-order)
      set_tests_properties(multigrid_gravity_sphere_order PROPERTIES PROCESSORS ${sphere_ranks})
      foreach(profile IN ITEMS original smooth)
        set(profile_args)
        if(profile STREQUAL "smooth")
          set(profile_args --smooth)
        endif()
        add_test(NAME multigrid_gravity_fourth_${profile} COMMAND "${MPIEXEC_EXECUTABLE}"
          "${MPIEXEC_NUMPROC_FLAG}" ${sphere_ranks} ${MPIEXEC_PREFLAGS}
          $<TARGET_FILE:multigrid_gravity_sphere> ${MPIEXEC_POSTFLAGS} --check-order --multigrid_order=4 ${profile_args})
        set_tests_properties(multigrid_gravity_fourth_${profile} PROPERTIES PROCESSORS ${sphere_ranks})
      endforeach()
      foreach(order IN ITEMS 2 4)
        add_test(NAME multigrid_gravity_polytrope_order${order} COMMAND "${MPIEXEC_EXECUTABLE}"
          "${MPIEXEC_NUMPROC_FLAG}" ${sphere_ranks} ${MPIEXEC_PREFLAGS}
          $<TARGET_FILE:multigrid_gravity_sphere> ${MPIEXEC_POSTFLAGS} --polytrope=3 --check-order --multigrid_order=${order})
        set_tests_properties(multigrid_gravity_polytrope_order${order} PROPERTIES PROCESSORS ${sphere_ranks})
        add_test(NAME multigrid_gravity_polytrope_nodal_order${order} COMMAND "${MPIEXEC_EXECUTABLE}"
          "${MPIEXEC_NUMPROC_FLAG}" ${sphere_ranks} ${MPIEXEC_PREFLAGS}
          $<TARGET_FILE:multigrid_gravity_sphere> ${MPIEXEC_POSTFLAGS} --polytrope=3 --nodal --check-order --multigrid_order=${order})
        set_tests_properties(multigrid_gravity_polytrope_nodal_order${order} PROPERTIES PROCESSORS ${sphere_ranks})
      endforeach()
    endif()
  endif()
endif()

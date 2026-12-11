# Copyright (c) 2019 AUTHORS
#
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

add_subdirectory(eos)
add_subdirectory(fmm)
add_subdirectory(silo_ghosts)

add_test(NAME test_problems.reject_hydro_am
  COMMAND ${CMAKE_COMMAND} -DOCTOTIGER=$<TARGET_FILE:octotiger>
    -P ${CMAKE_CURRENT_SOURCE_DIR}/reject_hydro_am.cmake)
if(OCTOTIGER_WITH_CUDA OR OCTOTIGER_WITH_PAN_CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_executable(pan_dg_cuda_parity_test pan_dg_cuda_parity.cpp)
  target_link_libraries(pan_dg_cuda_parity_test PRIVATE unitiger_pan_dg CUDA::cudart)
  add_test(NAME test_problems.pan_dg_cuda_parity COMMAND pan_dg_cuda_parity_test)
  set_tests_properties(test_problems.pan_dg_cuda_parity PROPERTIES LABELS "hydro;CUDA"
    RESOURCE_LOCK gravity_gpu SKIP_RETURN_CODE 77 TIMEOUT 120)
endif()
if(OCTOTIGER_WITH_CUDA)
  add_executable(ppm4_hydro_cuda_test ppm4_hydro.cpp)
  target_include_directories(ppm4_hydro_cuda_test PRIVATE "${PROJECT_SOURCE_DIR}")
  target_compile_definitions(ppm4_hydro_cuda_test PRIVATE PPM4_CUDA_TEST
    OCTOTIGER_PPM4_CUDA_KERNEL=${ppm4_cuda_kernel})
  target_link_libraries(ppm4_hydro_cuda_test PRIVATE hydrolib CUDA::cudart)
  add_test(NAME test_problems.ppm4_hydro_cuda COMMAND ppm4_hydro_cuda_test)
  set_tests_properties(test_problems.ppm4_hydro_cuda PROPERTIES LABELS CUDA
    RESOURCE_LOCK gravity_gpu SKIP_RETURN_CODE 77 TIMEOUT 120)
  add_executable(hanawa_sources_cuda_test hanawa_sources_cuda.cu ../src/hanawa_sources_cuda.cu)
  target_include_directories(hanawa_sources_cuda_test PRIVATE "${PROJECT_SOURCE_DIR}")
  target_compile_definitions(hanawa_sources_cuda_test PRIVATE OCTOTIGER_GRIDDIM=${OCTOTIGER_WITH_GRIDDIM})
  set_target_properties(hanawa_sources_cuda_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  add_test(NAME hanawa_sources_cuda_parity COMMAND hanawa_sources_cuda_test)
  set_tests_properties(hanawa_sources_cuda_parity PROPERTIES LABELS CUDA RESOURCE_LOCK gravity_gpu)
endif()

foreach(check ppm4_hydro hanawa_sources ssprk104 pan_ader pan_nodes pan_dg_numerics pan_dg_poisson pan_dg_self_gravity pan_dg_gravity_work)
  add_executable(${check}_test ${check}.cpp)
  target_include_directories(${check}_test PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_features(${check}_test PRIVATE cxx_std_17)
  add_test(NAME test_problems.${check} COMMAND ${check}_test)
  set_tests_properties(test_problems.${check} PROPERTIES PROCESSORS 1 TIMEOUT 120)
endforeach()

foreach(check pan_dg_numerics pan_dg_poisson pan_dg_self_gravity pan_dg_gravity_work)
  target_link_libraries(${check}_test PRIVATE unitiger_pan_dg)
endforeach()
add_executable(pan_subcell_test pan_subcell.cpp)
target_link_libraries(pan_subcell_test PRIVATE unitiger_pan_dg)
add_test(NAME test_problems.pan_subcell COMMAND pan_subcell_test)
if(OCTOTIGER_WITH_CUDA OR OCTOTIGER_WITH_PAN_CUDA)
  target_compile_definitions(pan_subcell_test PRIVATE OCTOTIGER_HAVE_PAN_CUDA)
  target_link_libraries(pan_subcell_test PRIVATE CUDA::cudart)
  add_test(NAME test_problems.pan_subcell_cuda COMMAND pan_subcell_test --cuda)
  set_tests_properties(test_problems.pan_subcell_cuda PROPERTIES LABELS "hydro;CUDA" RESOURCE_LOCK gravity_gpu SKIP_RETURN_CODE 77)
endif()
add_executable(pan_integrator_evolution_test pan_integrator_evolution.cpp)
target_link_libraries(pan_integrator_evolution_test PRIVATE unitiger_pan_dg)
add_test(NAME test_problems.pan_integrator_evolution COMMAND pan_integrator_evolution_test)
set_tests_properties(test_problems.pan_integrator_evolution PROPERTIES LABELS hydro TIMEOUT 180)
if(OCTOTIGER_WITH_CUDA OR OCTOTIGER_WITH_PAN_CUDA)
  target_compile_definitions(pan_integrator_evolution_test PRIVATE OCTOTIGER_HAVE_CUDA)
  target_link_libraries(pan_integrator_evolution_test PRIVATE CUDA::cudart)
  add_test(NAME test_problems.pan_integrator_evolution_cuda COMMAND pan_integrator_evolution_test cuda)
  set_tests_properties(test_problems.pan_integrator_evolution_cuda PROPERTIES
    LABELS "hydro;CUDA" RESOURCE_LOCK gravity_gpu SKIP_RETURN_CODE 77 TIMEOUT 180)
endif()
add_test(NAME test_problems.pan_ader_self_gravity COMMAND pan_dg_self_gravity_test ader)
set_tests_properties(test_problems.pan_ader_self_gravity PROPERTIES LABELS "hydro;gravity" TIMEOUT 180)
if(OCTOTIGER_WITH_CUDA OR OCTOTIGER_WITH_PAN_CUDA)
  find_package(CUDAToolkit REQUIRED)
  target_compile_definitions(pan_dg_self_gravity_test PRIVATE OCTOTIGER_HAVE_CUDA)
  target_link_libraries(pan_dg_self_gravity_test PRIVATE CUDA::cudart)
  add_test(NAME test_problems.pan_dg_self_gravity_cuda COMMAND pan_dg_self_gravity_test cuda)
  add_test(NAME test_problems.pan_ader_self_gravity_cuda COMMAND pan_dg_self_gravity_test cuda ader)
  set_tests_properties(test_problems.pan_dg_self_gravity_cuda test_problems.pan_ader_self_gravity_cuda PROPERTIES
    LABELS "hydro;gravity;CUDA" RESOURCE_LOCK gravity_gpu SKIP_RETURN_CODE 77 TIMEOUT 120)
endif()
if(OCTOTIGER_WITH_MULTIGRID_GRAVITY)
  add_executable(pan_octree_mortar_test pan_octree_mortar.cpp)
  target_link_libraries(pan_octree_mortar_test PRIVATE octolib)
  add_test(NAME test_problems.pan_octree_mortar COMMAND pan_octree_mortar_test)
  set_tests_properties(test_problems.pan_octree_mortar PROPERTIES LABELS "hydro;gravity" TIMEOUT 60)
  if(MPIEXEC_EXECUTABLE AND MPIEXEC_MAX_NUMPROCS GREATER_EQUAL 2)
    add_test(NAME test_problems.pan_octree_mortar_mpi COMMAND ${MPIEXEC_EXECUTABLE}
      ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS} $<TARGET_FILE:pan_octree_mortar_test> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(test_problems.pan_octree_mortar_mpi PROPERTIES LABELS "hydro;gravity;MPI" PROCESSORS 2 TIMEOUT 60)
  endif()
  add_executable(pan_octree_oe_test pan_octree_oe.cpp)
  target_link_libraries(pan_octree_oe_test PRIVATE octolib)
  add_test(NAME test_problems.pan_octree_oe COMMAND pan_octree_oe_test)
  set_tests_properties(test_problems.pan_octree_oe PROPERTIES LABELS "hydro;gravity" TIMEOUT 60)
endif()
if(OCTOTIGER_WITH_MULTIGRID_GRAVITY AND (OCTOTIGER_WITH_CUDA OR OCTOTIGER_WITH_PAN_CUDA))
  find_package(CUDAToolkit REQUIRED)
  target_link_libraries(pan_octree_mortar_test PRIVATE CUDA::cudart)
  target_compile_definitions(pan_octree_mortar_test PRIVATE OCTOTIGER_HAVE_PAN_CUDA)
  add_test(NAME test_problems.pan_octree_mortar_cuda COMMAND pan_octree_mortar_test --cuda)
  set_tests_properties(test_problems.pan_octree_mortar_cuda PROPERTIES LABELS "hydro;gravity;CUDA"
    RESOURCE_LOCK gravity_gpu SKIP_RETURN_CODE 77 TIMEOUT 60)
  target_link_libraries(pan_octree_oe_test PRIVATE CUDA::cudart)
  target_compile_definitions(pan_octree_oe_test PRIVATE OCTOTIGER_HAVE_PAN_CUDA)
  add_test(NAME test_problems.pan_octree_oe_cuda COMMAND pan_octree_oe_test --cuda)
  set_tests_properties(test_problems.pan_octree_oe_cuda PROPERTIES LABELS "hydro;gravity;CUDA"
    RESOURCE_LOCK gravity_gpu SKIP_RETURN_CODE 77 TIMEOUT 60)
  add_executable(pan_ldg_cuda_test pan_ldg_cuda.cpp)
  target_link_libraries(pan_ldg_cuda_test PRIVATE unitiger_pan_dg CUDA::cudart)
  add_test(NAME test_problems.pan_ldg_cuda COMMAND pan_ldg_cuda_test)
  set_tests_properties(test_problems.pan_ldg_cuda PROPERTIES
    LABELS "gravity;CUDA" RESOURCE_LOCK gravity_gpu SKIP_RETURN_CODE 77 TIMEOUT 120)
endif()
find_package(Python3 QUIET COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
  add_test(NAME test_problems.pan_dg_evolution
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/pan_hydro_comparison.py
      --unitiger $<TARGET_FILE:unitiger> --methods pan_dg --backends simd
      --levels 0 1 --threads 1 --repeats 1 --min-dg-order 3.5
      --output ${CMAKE_CURRENT_BINARY_DIR}/pan_dg_evolution.csv)
  set_tests_properties(test_problems.pan_dg_evolution PROPERTIES LABELS hydro TIMEOUT 120)
endif()
target_compile_definitions(ppm4_hydro_test PRIVATE OCTOTIGER_PPM4_CPU_KERNEL=${ppm4_cpu_kernel}
  "$<$<BOOL:${OCTOTIGER_WITH_FAST_FP_CONTRACT}>:OCTOTIGER_HAVE_FAST_FP>")
if(OCTOTIGER_WITH_KOKKOS AND OCTOTIGER_KOKKOS_SIMD_LIBRARY STREQUAL "KOKKOS" AND ppm4_cpu_kernel GREATER 0)
  # Inherit the host SIMD ABI and headers selected for the production kernel.
  target_link_libraries(ppm4_hydro_test PRIVATE hydrolib)
  target_compile_definitions(ppm4_hydro_test PRIVATE PPM4_KOKKOS_TEST)
  set_tests_properties(test_problems.ppm4_hydro PROPERTIES LABELS "hydro;Kokkos")
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|IntelLLVM")
  target_compile_options(ppm4_hydro_test PRIVATE ${octotiger_host_arch_options} -fno-fast-math -ffp-contract=${octotiger_host_fp_contract})
endif()

if(OCTOTIGER_WITH_GRIDDIM EQUAL 8)
  if(Python3_Interpreter_FOUND)
    add_test(NAME test_problems.ppm4_evolution
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/ppm4_convergence.py
        $<TARGET_FILE:octotiger> --levels 1 2)
    set_tests_properties(test_problems.ppm4_evolution PROPERTIES
      PROCESSORS 2 TIMEOUT 300 LABELS hydro)
    add_test(NAME test_problems.ppm4_ssprk104_evolution
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/ppm4_convergence.py
        $<TARGET_FILE:octotiger> --hydro-reconstruction ppm4_ssprk104
        --cfl 0.16666666666666667 --time 0.24 --levels 1 2)
    set_tests_properties(test_problems.ppm4_ssprk104_evolution PROPERTIES
      PROCESSORS 2 TIMEOUT 300 LABELS hydro)
    if(OCTOTIGER_WITH_MULTIGRID_GRAVITY)
      add_executable(pan_octree_snapshot pan_octree_snapshot.cpp)
      target_compile_features(pan_octree_snapshot PRIVATE cxx_std_17)
      target_include_directories(pan_octree_snapshot PRIVATE ${PROJECT_SOURCE_DIR})
      target_link_libraries(pan_octree_snapshot PRIVATE Silo::silo)
      set(pan_octree_command ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/pan_octree.py
        $<TARGET_FILE:octotiger> $<TARGET_FILE:pan_octree_snapshot>)
      add_test(NAME test_problems.pan_dual_restart COMMAND ${pan_octree_command} --dual-restart)
      set_tests_properties(test_problems.pan_dual_restart PROPERTIES PROCESSORS 1 TIMEOUT 300 LABELS "hydro;gravity")
      add_test(NAME test_problems.pan_amr_star COMMAND ${pan_octree_command} --amr-star)
      set_tests_properties(test_problems.pan_amr_star PROPERTIES PROCESSORS 1 TIMEOUT 1800 LABELS "hydro;gravity;AMR")
      add_test(NAME test_problems.pan_octree_fv COMMAND ${pan_octree_command} --fv --nodes lobatto)
      set_tests_properties(test_problems.pan_octree_fv PROPERTIES PROCESSORS 2 TIMEOUT 1800 LABELS "hydro;gravity")
      foreach(method IN ITEMS ssprk54 ssprk104 ader)
        set(method_options)
        if(method STREQUAL "ssprk54")
          set(method_options --limiter linear --nodes lobatto)
        elseif(method STREQUAL "ssprk104")
          set(method_options --limiter none)
        endif()
        add_test(NAME test_problems.pan_octree_${method} COMMAND ${pan_octree_command} --integrator ${method} ${method_options})
        set_tests_properties(test_problems.pan_octree_${method} PROPERTIES PROCESSORS 2 TIMEOUT 1800 LABELS "hydro;gravity")
      endforeach()
      add_test(NAME test_problems.pan_octree COMMAND ${pan_octree_command})
      set_tests_properties(test_problems.pan_octree PROPERTIES PROCESSORS 2 TIMEOUT 1800 LABELS "hydro;gravity")
      if(HPX_WITH_PARCELPORT_MPI)
        find_package(MPI REQUIRED COMPONENTS CXX)
        if(MPIEXEC_EXECUTABLE AND MPIEXEC_MAX_NUMPROCS GREATER_EQUAL 2)
          add_test(NAME test_problems.pan_octree_mpi COMMAND ${pan_octree_command}
            --mpi ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS})
          set_tests_properties(test_problems.pan_octree_mpi PROPERTIES PROCESSORS 4 TIMEOUT 1800 LABELS "hydro;gravity;MPI")
        endif()
      endif()
      if(OCTOTIGER_WITH_CUDA OR OCTOTIGER_WITH_PAN_CUDA)
        find_package(CUDAToolkit REQUIRED)
        target_link_libraries(pan_octree_snapshot PRIVATE CUDA::cudart)
        target_compile_definitions(pan_octree_snapshot PRIVATE PAN_TEST_CUDA)
        add_test(NAME test_problems.pan_octree_amr_star_cuda COMMAND ${pan_octree_command} --cuda --amr-star)
        set_tests_properties(test_problems.pan_octree_amr_star_cuda PROPERTIES PROCESSORS 1 TIMEOUT 1800
          LABELS "hydro;gravity;AMR;CUDA" RESOURCE_LOCK gravity_gpu SKIP_RETURN_CODE 77)
        add_test(NAME test_problems.pan_octree_cuda COMMAND ${pan_octree_command} --cuda)
        add_test(NAME test_problems.pan_octree_fv_cuda COMMAND ${pan_octree_command} --cuda --fv --nodes lobatto)
        add_test(NAME test_problems.pan_octree_ssprk54_cuda COMMAND ${pan_octree_command}
          --cuda --integrator ssprk54 --limiter linear --nodes lobatto)
        set_tests_properties(test_problems.pan_octree_cuda test_problems.pan_octree_fv_cuda
          test_problems.pan_octree_ssprk54_cuda PROPERTIES PROCESSORS 2 TIMEOUT 1800
          LABELS "hydro;gravity;CUDA" RESOURCE_LOCK gravity_gpu SKIP_RETURN_CODE 77)
      endif()
      add_test(NAME test_problems.hanawa_coupled_step
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/hanawa_coupled.py $<TARGET_FILE:octotiger>)
      set_tests_properties(test_problems.hanawa_coupled_step PROPERTIES
        PROCESSORS 2 TIMEOUT 120 LABELS "hydro;gravity")
    endif()
  endif()
endif()

# Reject field differences and mismatched meshes/object inventories.
# The reference files include retired variables and their per-block outflows.
set(OCTOTIGER_SILODIFF_EXCLUDE "lx,ly,lz,lx_outflow,ly_outflow,lz_outflow,idle_rate,locality,/_hdf5libinfo,/_silolibinfo")
set(OCTOTIGER_SILODIFF_FAIL_PATTERN "[.]vals|appears only in file")

# Allow reference data to be maintained in an independent checkout.
set(OCTOTIGER_TESTDATA_DIR "${PROJECT_SOURCE_DIR}/octotiger-testdata" CACHE PATH
    "Directory containing Octo-Tiger reference test data")

if (EXISTS "${OCTOTIGER_TESTDATA_DIR}/sphere.silo" AND IS_DIRECTORY "${OCTOTIGER_TESTDATA_DIR}")
    if (OCTOTIGER_WITH_BLAST_TEST)
        add_subdirectory(blast)
    endif()
    # add_subdirectory(marshak)
    add_subdirectory(rotating_star)
    add_subdirectory(sod)
    add_subdirectory(sphere)
    add_subdirectory(star)
    add_subdirectory(wd_equilibrium)
else()
  message(FATAL_ERROR "Could not find directory containing the test reference files (tested with sphere.silo)! "
   "Is the submodule initialized? To fix check out all submodules (run <git submodule update --init --recursive> within the octotiger directory) "
   "or set OCTOTIGER_TESTDATA_DIR to an independent checkout, or compile with OCTOTIGER_WITH_TESTS=OFF")
endif()

# Copyright (c) 2015 Thomas Heller
# Copyright (c) 2015 Dominic Marcello
# Copyright (c) 2018-2019 Parsa Amini
# Copyright (c) 2018-2022 Gregor Daiß
# Copyright (c) 2019-2020 Theresa Pollinger

#
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

cmake_minimum_required(VERSION 3.14.2)
cmake_policy(VERSION 3.14.2)

# Libraries linked via full path no longer produce linker search paths.
cmake_policy(SET CMP0003 NEW)
cmake_policy(SET CMP0074 NEW)

project(octotiger CXX C)

# Search path for CMake modules to be loaded by include() and find_package()
list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")

set(OCTOTIGER_CXX_STANDARD "17")
option(OCTOTIGER_WITH_CXX17 "Compile Octo-Tiger with c++17" OFF)
option(OCTOTIGER_WITH_CXX20 "Compile Octo-Tiger with c++20" OFF)
if (OCTOTIGER_WITH_CXX17)
  set(OCTOTIGER_CXX_STANDARD "17")
elseif(OCTOTIGER_WITH_CXX20)
  set(OCTOTIGER_CXX_STANDARD "20")
else()
  set(OCTOTIGER_CXX_STANDARD "17")
  set(OCTOTIGER_WITH_CXX17 ON)
  message(INFO " No valid CXX Standard set. Using the default ${OCTOTIGER_CXX_STANDARD}")
endif()
set(CMAKE_CXX_STANDARD ${OCTOTIGER_CXX_STANDARD})
################################################################################
# Options
################################################################################
option(OCTOTIGER_DISABLE_ILIST "Disables the interaction list to allow larger sub-grids for hydro-only scenarios!" OFF)
option(OCTOTIGER_WITH_UNBUFFERED_STDOUT "Disable stdout buffering on all localities for debugging" OFF)
option(OCTOTIGER_WITH_GRAV_PAR "Enable parallelism in gravitational solver" OFF)
option(OCTOTIGER_WITH_MULTIGRID_GRAVITY "Build the MPI multigrid gravity solver and node action" OFF)
option(OCTOTIGER_WITH_RADIATION "Enable radiation transport solver" OFF)
option(OCTOTIGER_WITH_CUDA "Enable CUDA kernels" OFF)
option(OCTOTIGER_WITH_PAN_CUDA "Build native Pan and multigrid CUDA kernels independently of HPX CUDA executors" OFF)
if(OCTOTIGER_WITH_PAN_CUDA AND NOT OCTOTIGER_WITH_CUDA)
  enable_language(CUDA)
endif()
option(OCTOTIGER_WITH_HIP "Enable HIP kernels" OFF)
option(OCTOTIGER_WITH_KOKKOS "Enable the build with Kokkos" OFF)
option(OCTOTIGER_SPACK_BUILD "Project is build with the spack package" OFF)
option(OCTOTIGER_WITH_BLAST_TEST "Enable the Blast test" ON)
option(OCTOTIGER_WITH_BOOST_MULTIPRECISION
  "Use Boost.Multiprecision Instead of GCC Quad-Precision Math Library" OFF)
option(OCTOTIGER_WITH_QUADMATH "Enable sections using GCC Quad-Precision Math Library" ON)
option(OCTOTIGER_WITH_Vc "" ON)
# Re-enables Vc datatypes in the octotiger parts - use with caution
option(OCTOTIGER_WITH_LEGACY_Vc "" OFF)
# Use workaround to make Intel GPUs work as intended
# May cause rare segfault during cleanup when using the KOKKOS SYCL backend on NVIDIA hardware
option(OCTOTIGER_WITH_INTEL_GPU_WORKAROUND "This activates a workaround that enables SYCL builds to run on Intel GPUs with Octotiger (but cause problems for SYCL builds with CUDA" OFF)

# TODO Can these safely be removed? They should be deprecated
option(OCTOTIGER_WITH_AVX "" OFF)
option(OCTOTIGER_WITH_AVX2 "" OFF)
option(OCTOTIGER_WITH_AVX512 "" OFF)

option(OCTOTIGER_WITH_TESTS "Enable tests" ON)
option(OCTOTIGER_WITH_SCF_TESTS "Enable SCF numerical tests without reference data"
  ${OCTOTIGER_WITH_TESTS})
set(OCTOTIGER_WITH_GRIDDIM "8" CACHE STRING "Grid size")
set(OCTOTIGER_WITH_MAX_NUMBER_FIELDS "12" CACHE STRING "Maximum allowed nf_ (number fields)")
set(OCTOTIGER_THETA_MINIMUM "0.34" CACHE STRING "Minimal allowed theta value - important for optimizations")
option(OCTOTIGER_WITH_DOCU "Enable the target to build the documentation" OFF)

option(OCTOTIGER_WITH_FAST_FP_CONTRACT "Enable fp-contract=fast for CPU- and fmad for GPU kernels. Causes results of CPU and GPU to slightly differ (<1e-19) " OFF) # about 1e-20 in level 3 sod test

# Options for comparing different backends
option(OCTOTIGER_WITH_MONOPOLE_HOST_HPX_EXECUTOR 
  "Use Kokkos HPX backend for host execution of monopole kernels (ON) or serial host backend (OFF)" OFF)
option(OCTOTIGER_WITH_MULTIPOLE_HOST_HPX_EXECUTOR 
  "Use Kokkos HPX backend for host execution of multipole kernels (ON) or serial host backend (OFF)" OFF)
option(OCTOTIGER_WITH_HYDRO_HOST_HPX_EXECUTOR 
  "Use Kokkos HPX backend for host execution of hydro kernels (ON) or serial host backend (OFF)" OFF)
option(OCTOTIGER_WITH_POLLING_EXECUTORS  
  "Use the polling executors, not the callback ones" ON)
set(OCTOTIGER_WITH_KOKKOS_MULTIPOLE_TASKS "1" CACHE STRING "Tasks per multipole kernel launch with KOKKOS HPX (allowed values 1 4 16 64).")
set(OCTOTIGER_WITH_KOKKOS_MONOPOLE_TASKS "1" CACHE STRING "Tasks per monopole kernel launch with KOKKOS HPX (allowed values 1 4 16).")
set(OCTOTIGER_WITH_KOKKOS_HYDRO_TASKS "1" CACHE STRING "Tasks per hydro kernel launch with KOKKOS HPX.")

set(OCTOTIGER_ARCH_FLAG "-march=native"
  CACHE STRING "Arch flag for compilations" )
# Choose once per build so the face loops have no runtime dispatch.
set(OCTOTIGER_PPM4_CPU_KERNEL "paired" CACHE STRING "PPM4 host kernel")
set(ppm4_cpu_choices baseline cached streaming paired)
set_property(CACHE OCTOTIGER_PPM4_CPU_KERNEL PROPERTY STRINGS ${ppm4_cpu_choices})
list(FIND ppm4_cpu_choices "${OCTOTIGER_PPM4_CPU_KERNEL}" ppm4_cpu_kernel)
if(ppm4_cpu_kernel EQUAL -1)
  message(FATAL_ERROR "Unknown PPM4 CPU kernel '${OCTOTIGER_PPM4_CPU_KERNEL}'. Choose from ${ppm4_cpu_choices}")
endif()
set_property(SOURCE src/unitiger/ppm4_cpu.cpp APPEND PROPERTY COMPILE_DEFINITIONS
  OCTOTIGER_PPM4_CPU_KERNEL=${ppm4_cpu_kernel})

set(OCTOTIGER_CUDA_ARCH "sm_50"
  CACHE STRING "Compile for this CUDA arch" )
set(OCTOTIGER_PPM4_CUDA_KERNEL "auto" CACHE STRING "PPM4 native CUDA kernel")
set(ppm4_cuda_choices auto baseline directions tiled specialized)
set_property(CACHE OCTOTIGER_PPM4_CUDA_KERNEL PROPERTY STRINGS ${ppm4_cuda_choices})
if(NOT OCTOTIGER_PPM4_CUDA_KERNEL IN_LIST ppm4_cuda_choices)
  message(FATAL_ERROR "Unknown PPM4 CUDA kernel '${OCTOTIGER_PPM4_CUDA_KERNEL}'. Choose from ${ppm4_cuda_choices}")
endif()
set(ppm4_cuda_kernel "${OCTOTIGER_PPM4_CUDA_KERNEL}")
if(ppm4_cuda_kernel STREQUAL "auto")
  # The A100 tile uses about half the directional scratch and led the coupled benchmark.
  # Other architectures retain the fixed-size launch schedule.
  set(ppm4_cuda_kernel specialized)
  if("${CMAKE_CUDA_ARCHITECTURES}" MATCHES "^80(-real|-virtual)?$" OR
      (NOT CMAKE_CUDA_ARCHITECTURES AND OCTOTIGER_CUDA_ARCH STREQUAL "sm_80"))
    set(ppm4_cuda_kernel tiled)
  endif()
endif()
set_property(SOURCE src/unitiger/hydro_impl/ppm4_cuda_interface.cpp APPEND PROPERTY COMPILE_DEFINITIONS
  OCTOTIGER_PPM4_CUDA_KERNEL=${ppm4_cuda_kernel})

set(OCTOTIGER_KOKKOS_SIMD_LIBRARY "KOKKOS" CACHE STRING "Choose either KOKKOS (for kokkos simd types) or STD (for std::experimental::simd.") 
set(OCTOTIGER_KOKKOS_SIMD_EXTENSION "DISCOVER" CACHE STRING "Choose either AVX512 AVX2 VSX NEON SVE SCALAR or DISCOVER (automatic discovery)") 
set(OCTOTIGER_SVE_LEN "512" CACHE STRING "Choose number of bits for SVE (must be 128, 256 or 512)") 

# silence warnings for deprecated HPX includes
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-cpp")

# add -fPIC option to avoid this error:
# https://cmake.org/pipermail/cmake/2015-January/059513.html 
# in case of relocatable device code
# (modifying CMAKE_CUDA_(CXX_)_FLAGS did not help, 
# so we keep this flag at the cost of duplicating it for host code)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fPIC")

################################################################################
# Spack setup
################################################################################
# see https://spack.readthedocs.io/en/latest/workflows.html#write-the-cmake-build
if (OCTOTIGER_SPACK_BUILD)
  set(CMAKE_MACOSX_RPATH 1)
  set(CMAKE_SKIP_BUILD_RPATH  FALSE)
  set(CMAKE_BUILD_WITH_INSTALL_RPATH FALSE)
  set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)
  list(FIND CMAKE_PLATFORM_IMPLICIT_LINK_DIRECTORIES "${CMAKE_INSTALL_PREFIX}/lib" isSystemDir)
  if("${isSystemDir}" STREQUAL "-1")
    set(CMAKE_INSTALL_RPATH "${CMAKE_INSTALL_PREFIX}/lib")
  endif("${isSystemDir}" STREQUAL "-1")
  include_directories($ENV{SPACK_TRANSITIVE_INCLUDE_PATH})
endif()
################################################################################
# Find required packages
################################################################################
# Vc probes the host compiler with -dumpversion and -print-prog-name=as,
# which nvcc_wrapper forwards to NVCC. Run only Vc discovery through the
# selected CUDA host compiler, then restore the CUDA wrapper for the build.
get_filename_component(OCTOTIGER_CXX_DRIVER "${CMAKE_CXX_COMPILER}" NAME)
if(OCTOTIGER_WITH_CUDA AND OCTOTIGER_CXX_DRIVER STREQUAL "nvcc_wrapper"
   AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CUDA_HOST_COMPILER)
  set(OCTOTIGER_VC_SAVED_CXX_COMPILER "${CMAKE_CXX_COMPILER}")
  set(CMAKE_CXX_COMPILER "${CMAKE_CUDA_HOST_COMPILER}")
endif()
find_package(Vc REQUIRED)
if(DEFINED OCTOTIGER_VC_SAVED_CXX_COMPILER)
  set(CMAKE_CXX_COMPILER "${OCTOTIGER_VC_SAVED_CXX_COMPILER}")
  unset(OCTOTIGER_VC_SAVED_CXX_COMPILER)
endif()
unset(OCTOTIGER_CXX_DRIVER)
find_package(HPX REQUIRED NO_CMAKE_PACKAGE_REGISTRY 1.8.1)
find_package(CPPuddle REQUIRED)
find_package(Silo REQUIRED)
find_package(Boost COMPONENTS filesystem program_options REQUIRED)
add_library(octotiger_stacktrace STATIC src/stack_trace.cpp)
target_include_directories(octotiger_stacktrace PUBLIC "${PROJECT_SOURCE_DIR}")
target_link_libraries(octotiger_stacktrace PRIVATE Boost::boost ${CMAKE_DL_LIBS})
if(NOT MSVC)
  # The addr2line backend in older Boost releases cannot relocate PIE addresses.
  # Use Boost's header-only backend so a Boost build that omitted this optional
  # component still works with an explicitly supplied libbacktrace.
  find_package(Libbacktrace REQUIRED)
  target_link_libraries(octotiger_stacktrace PRIVATE Libbacktrace::libbacktrace)
  target_compile_definitions(octotiger_stacktrace PRIVATE BOOST_STACKTRACE_USE_BACKTRACE)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(octotiger_stacktrace PUBLIC
    "$<$<COMPILE_LANGUAGE:CXX>:-fno-omit-frame-pointer>")
endif()
if(NOT MSVC)
  find_package(Threads REQUIRED)  # Required by target gen_rotating_star_init
endif()

if(OCTOTIGER_WITH_CUDA)
  if (NOT ("${CMAKE_CXX_COMPILER_ID}" STREQUAL "Clang"))
    enable_language(CUDA)
    set(MY_CUDA_FLAGS -Xptxas=-fmad=true,-dlcm=cg,--opt-level=4)
    #string(APPEND HPX_CUDA_CLANG_FLAGS " -fast-math -Xcuda-ptxas -v")
    string(APPEND CUDA_NVCC_FLAGS ";-Xptxas=-v,-fmad=true,--opt-level=4")
  endif()

  if(OCTOTIGER_WITH_CXX20 AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12)
    message(FATAL_ERROR "CUDA builds with C++20 are not supported right now")
  endif()
  if (OCTOTIGER_WITH_LEGACY_Vc)
    message(FATAL_ERROR " CUDA cannot be used together with OCTOTIGER_WITH_LEGACY_Vc!")
  endif()
endif()

if(OCTOTIGER_WITH_KOKKOS)
  message(INFO " KOKKOS support is turned on!")
  if(OCTOTIGER_WITH_HYDRO_HOST_HPX_EXECUTOR)
    message(INFO " requiring kokkos 4.0.99")
    find_package(Kokkos REQUIRED 4.0.99) # contains fixes for the HPX team policy
  else()
    find_package(Kokkos REQUIRED 3.5.99)
  endif()
  find_package(HPXKokkos REQUIRED 0.3.0)
  if (OCTOTIGER_WITH_LEGACY_Vc)
    message(FATAL_ERROR " Kokkos cannot be used together with OCTOTIGER_WITH_LEGACY_Vc!")
  endif()
  if(Kokkos_ENABLE_CUDA)
    if (NOT ("${CMAKE_CXX_COMPILER_ID}" STREQUAL "Clang"))
      enable_language(CUDA)
    endif()
  endif()
endif()

include(FetchContent)
FetchContent_Declare(
  kokkossimd
  GIT_REPOSITORY https://github.com/kokkos/simd-math.git
  # GIT_TAG        e81aea6e4b12653acdc759366c359a4309219dd4
  GIT_TAG        c845b7d9d8da461457cc5aa88fdda5923773a4bf
)
FetchContent_MakeAvailable(kokkossimd)
set(SVE_LENGTH ${OCTOTIGER_SVE_LEN})
FetchContent_Declare(
  svesimd
  GIT_REPOSITORY https://github.com/srinivasyadav18/sve.git
  GIT_TAG        a0582754c96f265b10e3c19d4fbd3e8d6debc321
)
FetchContent_MakeAvailable(svesimd)

################################################################################
# Set up Octo-Tiger target
################################################################################
# Octo-Tiger library sources
set(source_files
    src/compute_factor.cpp
    src/eos.cpp
    src/geometry.cpp
    src/grid_amr.cpp
    src/hanawa_sources.cpp
    src/grid.cpp
    src/grid_fmm.cpp
    src/grid_output.cpp
    src/grid_scf.cpp
    src/lane_emden.cpp
    src/new.cpp
    src/node_client.cpp
    src/node_location.cpp
    src/node_registry.cpp
    src/node_server.cpp
    src/node_server_actions_1.cpp
    src/node_server_actions_2.cpp
    src/node_server_actions_3.cpp
    src/physcon.cpp
    src/problem.cpp
    src/test_problems/wd_equilibrium.cpp
    src/options_processing.cpp
    src/profiler.cpp
    src/real.cpp
    src/roe.cpp
    src/scf_data.cpp
    src/scf_data.cpp
    src/io/silo.cpp
    src/io/silo_out.cpp
    src/io/silo_in.cpp
    src/taylor.cpp
    src/util.cpp
    src/common_kernel/interactions_iterators.cpp
    src/common_kernel/gravity_performance_counters.cpp
    src/cuda_util/cuda_scheduler.cpp
    src/monopole_interactions/legacy/cuda_monopole_interaction_interface.cpp
    src/monopole_interactions/legacy/monopole_cuda_kernel.cpp
    src/monopole_interactions/legacy/p2p_cpu_kernel.cpp
    src/monopole_interactions/legacy/monopole_interaction_interface.cpp
    src/monopole_interactions/monopole_kernel_interface.cpp
    src/multipole_interactions/multipole_kernel_interface.cpp
    src/monopole_interactions/util/calculate_stencil.cpp
    src/monopole_interactions/legacy/p2m_interaction_interface.cpp
    src/monopole_interactions/legacy/p2m_cpu_kernel.cpp
    src/multipole_interactions/legacy/multipole_interaction_interface.cpp
    src/multipole_interactions/legacy/cuda_multipole_interaction_interface.cpp
    src/multipole_interactions/legacy/multipole_cuda_kernel.cpp
    src/multipole_interactions/util/calculate_stencil.cpp
    src/multipole_interactions/legacy/multipole_cpu_kernel.cpp
    src/radiation/rad_grid.cpp
    src/test_problems/marshak/marshak.cpp
    src/test_problems/rotating_star/rotating_star.cpp
    src/test_problems/sod/sod.cpp
    src/test_problems/sod/exact_sod.cpp
    src/test_problems/amr/amr.cpp
    src/test_problems/blast/sedov.cpp

    src/unitiger/hydro_impl/hydro_boundary_exchange.cpp # TODO Move to different location - it's not unitiger
    src/unitiger/hydro_impl/hydro_boundary_exchange_vc.cpp
    src/unitiger/hydro_impl/hydro_boundary_exchange_cuda.cpp 

)

# Octo-Tiger library headers
set(header_files
    octotiger/config/export_definitions.hpp
    octotiger/channel.hpp
    octotiger/compute_factor.hpp
    octotiger/config.hpp
    octotiger/const.hpp
    octotiger/container_device.hpp
    octotiger/defs.hpp
    octotiger/diagnostics.hpp
    octotiger/eos.hpp
    octotiger/future.hpp
    octotiger/geometry.hpp
    octotiger/grid.hpp
    octotiger/grid_flattened_indices.hpp
    octotiger/grid_fmm.hpp
    octotiger/grid_scf.hpp
    octotiger/interaction_types.hpp
    octotiger/lane_emden.hpp
    octotiger/node_client.hpp
    octotiger/node_location.hpp
    octotiger/node_registry.hpp
    octotiger/node_server.hpp
    octotiger/physcon.hpp
    octotiger/problem.hpp
    octotiger/profiler.hpp
    octotiger/real.hpp
    octotiger/roe.hpp
    octotiger/safe_math.hpp
    octotiger/scf_data.hpp
    octotiger/io/silo.hpp
    octotiger/simd_legacy.hpp
    octotiger/space_vector.hpp
    octotiger/state.hpp
    octotiger/struct_eos.hpp
    octotiger/taylor.hpp
    octotiger/util.hpp
    octotiger/common_kernel/helper.hpp
    octotiger/common_kernel/interaction_constants.hpp
    octotiger/common_kernel/interactions_iterators.hpp
    octotiger/common_kernel/kernel_simd_types.hpp
    octotiger/common_kernel/kernel_taylor_set_basis.hpp
    octotiger/common_kernel/kernel_taylor_set_basis.hpp
    octotiger/common_kernel/multiindex.hpp
    octotiger/common_kernel/struct_of_array_data.hpp
    octotiger/common_kernel/kokkos_util.hpp
    octotiger/common_kernel/std_simd.hpp
    octotiger/common_kernel/gravity_performance_counters.hpp
    octotiger/compute_factor.hpp
    octotiger/cuda_util/cuda_global_def.hpp
    octotiger/cuda_util/cuda_helper.hpp
    octotiger/cuda_util/cuda_scheduler.hpp
    octotiger/monopole_interactions/util/calculate_stencil.hpp
    octotiger/monopole_interactions/legacy/cuda_monopole_interaction_interface.hpp
    octotiger/monopole_interactions/kernel/monopole_kernel_templates.hpp
    octotiger/monopole_interactions/legacy/p2m_interaction_interface.hpp
    octotiger/monopole_interactions/legacy/p2m_cpu_kernel.hpp
    octotiger/monopole_interactions/legacy/p2p_cpu_kernel.hpp
    octotiger/monopole_interactions/legacy/monopole_cuda_kernel.hpp
    octotiger/monopole_interactions/legacy/monopole_interaction_interface.hpp
    octotiger/multipole_interactions/util/calculate_stencil.hpp
    octotiger/multipole_interactions/kernel/compute_kernel_templates.hpp
    octotiger/multipole_interactions/legacy/cuda_multipole_interaction_interface.hpp
    octotiger/multipole_interactions/legacy/multipole_cpu_kernel.hpp
    octotiger/multipole_interactions/legacy/multipole_cuda_kernel.hpp
    octotiger/multipole_interactions/legacy/multipole_interaction_interface.hpp
    octotiger/radiation/cpu_kernel.hpp
    octotiger/radiation/cuda_kernel.hpp
    octotiger/radiation/implicit.hpp
    octotiger/radiation/kernel_interface.hpp
    octotiger/radiation/opacities.hpp
    octotiger/radiation/rad_grid.hpp
    octotiger/test_problems/rotating_star.hpp
    octotiger/test_problems/wd_equilibrium.hpp
    
)

list(APPEND octo_dependencies Silo::silo Vc::Vc Boost::boost Boost::program_options CPPuddle::buffer_manager CPPuddle::stream_manager)
# Can't completely remove Vc yet. compute_multipole and compute_expansions currently only work with Vc
#if(OCTOTIGER_WITH_Vc)
#  list(APPEND octo_dependencies Vc::Vc )
#endif()
if(OCTOTIGER_WITH_KOKKOS)
  list(APPEND octo_dependencies Kokkos::kokkos HPXKokkos::hpx_kokkos)
endif()

# Octo-Tiger library
add_hpx_library(
  optionslib
  DEPENDENCIES
  Boost::boost Boost::program_options Silo::silo CPPuddle::buffer_manager CPPuddle::stream_manager 
  SOURCES
    src/options.cpp
    # As we need silo to load the options and the options get saved via silo 
  HEADERS
    octotiger/options.hpp
    octotiger/options_enum.hpp
)

# Octo-Tiger library
add_hpx_library(
  octolib
  DEPENDENCIES
    optionslib
    hydrolib # grid.cpp requires the hydro solver 
    ${octo_dependencies}
  SOURCES
    ${source_files}
  HEADERS
    ${header_files}
)

set(hydro_header_files
    octotiger/unitiger/hydro.hpp
    octotiger/unitiger/physics.hpp
    octotiger/unitiger/physics_impl.hpp
    octotiger/unitiger/cell_geometry.hpp
    octotiger/unitiger/safe_real.hpp
    octotiger/unitiger/hydro_impl/boundaries.hpp
    octotiger/unitiger/hydro_impl/advance.hpp
    octotiger/unitiger/hydro_impl/output.hpp
    octotiger/unitiger/hydro_impl/hydro.hpp
    octotiger/unitiger/hydro_impl/reconstruct.hpp
    octotiger/unitiger/hydro_impl/flux.hpp
    octotiger/unitiger/hydro_impl/hydro_performance_counters.hpp
    octotiger/unitiger/radiation/radiation_physics.hpp
    octotiger/unitiger/radiation/radiation_physics_impl.hpp
    octotiger/test_problems/exact_sod.hpp
    octotiger/unitiger/hydro_impl/hydro_kernel_interface.hpp)

set(hydro_source_files
   src/unitiger/hydro.cpp
   src/unitiger/ppm4_cpu.cpp
   src/unitiger/hydro_impl/hydro_kernel_interface.cpp
   src/unitiger/hydro_impl/flux_cuda_kernel.cpp
   src/unitiger/hydro_impl/reconstruct_cuda_kernel.cpp
   src/unitiger/hydro_impl/hydro_kernel_interface.cpp
   src/unitiger/hydro_impl/hydro_cuda_interface.cpp
   src/unitiger/hydro_impl/hydro_performance_counters.cpp
   src/test_problems/sod/exact_sod.cpp)

set(cu_source_files
    src/multipole_interactions/legacy/multipole_cuda_kernel.cpp
    #src/multipole_interactions/multipole_kernel_interface.cpp
    src/monopole_interactions/legacy/monopole_cuda_kernel.cpp
    #src/monopole_interactions/monopole_kernel_interface.cpp
    src/unitiger/hydro_impl/hydro_boundary_exchange_cuda.cpp)
set(hydro_cu_source_files
   src/unitiger/hydro_impl/flux_cuda_kernel.cpp
   src/unitiger/hydro_impl/reconstruct_cuda_kernel.cpp)

 list(APPEND hydro_dependencies Silo::silo Boost::boost Boost::program_options CPPuddle::buffer_manager CPPuddle::stream_manager)
if(OCTOTIGER_WITH_Vc)
  list(APPEND hydro_dependencies Vc::Vc)
endif()
if(OCTOTIGER_WITH_KOKKOS)
  list(APPEND hydro_dependencies Kokkos::kokkos HPXKokkos::hpx_kokkos)
endif()

# TODO(daissgr) Rework to get flags from CXX_FLAGS - setting them manually overwrites any other flags...
# needs some reworking in general
if(OCTOTIGER_WITH_CUDA)
  list(APPEND hydro_source_files src/unitiger/hydro_impl/ppm4_cuda_interface.cpp src/unitiger/hydro_impl/ppm4_cuda_kernel.cpp)
  list(APPEND hydro_cu_source_files src/unitiger/hydro_impl/ppm4_cuda_kernel.cpp)
  if(OCTOTIGER_WITH_KOKKOS)
    if ("${CMAKE_CXX_COMPILER_ID}" STREQUAL "Clang")
      # Using different branches for the fp_contract setting as just setting the flags within the strings below did not work.
      # Just setting the fp_contract options as a string did not get picked up by CMAKE once the option changes, resulting in it reusing the cached object files instead of rebuilding it (until one manually deletes the cache..)
      if (OCTOTIGER_WITH_FAST_FP_CONTRACT)
        set_source_files_properties(${source_files} ${header_files} ${hydro_source_files} ${hydro_header_files} frontend/frontend-helper.cpp PROPERTIES COMPILE_FLAGS "  -x c++")
        set_source_files_properties(${hydro_cu_source_files} ${cu_source_files} src/monopole_interactions/monopole_kernel_interface.cpp
        src/unitiger/hydro_impl/hydro_kernel_interface.cpp PROPERTIES COMPILE_FLAGS " -xcuda -fno-fast-math -ffp-contract=fast --cuda-gpu-arch=${OCTOTIGER_CUDA_ARCH}")
        #-fassociative-math  kills it?
        set_source_files_properties(src/multipole_interactions/multipole_kernel_interface.cpp PROPERTIES COMPILE_FLAGS " -xcuda -fno-fast-math -ffp-contract=fast --cuda-gpu-arch=${OCTOTIGER_CUDA_ARCH}")
        set_source_files_properties(src/multipole_interactions/monopole_kernel_interface.cpp PROPERTIES COMPILE_FLAGS " -xcuda -fno-fast-math -ffp-contract=fast --cuda-gpu-arch=${OCTOTIGER_CUDA_ARCH}")
        # hydro needs no assiociate math
        set_source_files_properties(src/unitiger/hydro_impl/hydro_kernel_interface.cpp PROPERTIES COMPILE_FLAGS " -xcuda -fno-fast-math -ffp-contract=fast --cuda-gpu-arch=${OCTOTIGER_CUDA_ARCH}")
      else()
        set_source_files_properties(${source_files} ${header_files} ${hydro_source_files} ${hydro_header_files} frontend/frontend-helper.cpp PROPERTIES COMPILE_FLAGS "  -x c++")
        set_source_files_properties(${hydro_cu_source_files} ${cu_source_files} src/monopole_interactions/monopole_kernel_interface.cpp
        src/unitiger/hydro_impl/hydro_kernel_interface.cpp PROPERTIES COMPILE_FLAGS " -xcuda -fno-fast-math -ffp-contract=off --cuda-gpu-arch=${OCTOTIGER_CUDA_ARCH}")
        #-fassociative-math  kills it?
        set_source_files_properties(src/multipole_interactions/multipole_kernel_interface.cpp PROPERTIES COMPILE_FLAGS " -xcuda -fno-fast-math -ffp-contract=off --cuda-gpu-arch=${OCTOTIGER_CUDA_ARCH}")
        set_source_files_properties(src/multipole_interactions/monopole_kernel_interface.cpp PROPERTIES COMPILE_FLAGS " -xcuda -fno-fast-math -ffp-contract=off --cuda-gpu-arch=${OCTOTIGER_CUDA_ARCH}")
        # hydro needs no assiociate math
        set_source_files_properties(src/unitiger/hydro_impl/hydro_kernel_interface.cpp PROPERTIES COMPILE_FLAGS " -xcuda -fno-fast-math -ffp-contract=off --cuda-gpu-arch=${OCTOTIGER_CUDA_ARCH}")
      endif()
    else()
      # Using different branches for the fp_contract setting as just setting the flags within the strings below did not work.
      # Just setting the fp_contract options as a string did not get picked up by CMAKE once the option changes, resulting in it reusing the cached object files instead of rebuilding it (until one manually deletes the cache..)
      if (OCTOTIGER_WITH_FAST_FP_CONTRACT)
        set_source_files_properties(${cu_source_files} ${hydro_cu_source_files} src/unitiger/hydro_impl/hydro_kernel_interface.cpp src/multipole_interactions/multipole_kernel_interface.cpp src/monopole_interactions/monopole_kernel_interface.cpp PROPERTIES LANGUAGE CUDA)
        set_source_files_properties(${source_files} ${header_files} PROPERTIES COMPILE_FLAGS " -expt-relaxed-constexpr")
        set_source_files_properties(${hydro_cu_source_files} ${cu_source_files} PROPERTIES COMPILE_FLAGS "--ftz=true --prec-div=false --prec-sqrt=false --fmad=true --expt-extended-lambda -expt-relaxed-constexpr -Xptxas=-v -Xcompiler=${OCTOTIGER_ARCH_FLAG},-ffp-contract=fast")
        set_source_files_properties(src/unitiger/hydro_impl/hydro_kernel_interface.cpp PROPERTIES COMPILE_FLAGS " --ftz=true --prec-div=false --prec-sqrt=false --fmad=true --expt-extended-lambda -expt-relaxed-constexpr -Xptxas=-v -Xcompiler=${OCTOTIGER_ARCH_FLAG},-ffp-contract=fast")
        set_source_files_properties(src/multipole_interactions/multipole_kernel_interface.cpp PROPERTIES COMPILE_FLAGS " --ftz=true --prec-div=false --prec-sqrt=false --fmad=true --expt-extended-lambda -expt-relaxed-constexpr -Xptxas=-v -Xcompiler=${OCTOTIGER_ARCH_FLAG},-ffp-contract=fast")
        set_source_files_properties(src/monopole_interactions/monopole_kernel_interface.cpp PROPERTIES COMPILE_FLAGS " --ftz=true --prec-div=false --prec-sqrt=false --fmad=true --expt-extended-lambda -expt-relaxed-constexpr -Xptxas=-v -Xcompiler=${OCTOTIGER_ARCH_FLAG},-ffp-contract=fast")
      else()
        set_source_files_properties(${cu_source_files} ${hydro_cu_source_files} src/unitiger/hydro_impl/hydro_kernel_interface.cpp src/multipole_interactions/multipole_kernel_interface.cpp src/monopole_interactions/monopole_kernel_interface.cpp PROPERTIES LANGUAGE CUDA)
        set_source_files_properties(${source_files} ${header_files} PROPERTIES COMPILE_FLAGS " -expt-relaxed-constexpr")
        set_source_files_properties(${hydro_cu_source_files} ${cu_source_files} PROPERTIES COMPILE_FLAGS "--ftz=true --prec-div=false --prec-sqrt=false --fmad=false --expt-extended-lambda -expt-relaxed-constexpr -Xptxas=-v -Xcompiler=${OCTOTIGER_ARCH_FLAG},-ffp-contract=off")
        set_source_files_properties(src/unitiger/hydro_impl/hydro_kernel_interface.cpp PROPERTIES COMPILE_FLAGS " --ftz=true --prec-div=false --prec-sqrt=false --fmad=false --expt-extended-lambda -expt-relaxed-constexpr -Xptxas=-v -Xcompiler=${OCTOTIGER_ARCH_FLAG},-ffp-contract=off")
        set_source_files_properties(src/multipole_interactions/multipole_kernel_interface.cpp PROPERTIES COMPILE_FLAGS " --ftz=true --prec-div=false --prec-sqrt=false --fmad=false --expt-extended-lambda -expt-relaxed-constexpr -Xptxas=-v -Xcompiler=${OCTOTIGER_ARCH_FLAG},-ffp-contract=off")
        set_source_files_properties(src/monopole_interactions/monopole_kernel_interface.cpp PROPERTIES COMPILE_FLAGS " --ftz=true --prec-div=false --prec-sqrt=false --fmad=false --expt-extended-lambda -expt-relaxed-constexpr -Xptxas=-v -Xcompiler=${OCTOTIGER_ARCH_FLAG},-ffp-contract=off")
      endif()
    endif()
  else()
    #set_source_files_properties(${cu_source_files} ${hydro_cu_source_files} PROPERTIES LANGUAGE CUDA)
    if ("${CMAKE_CXX_COMPILER_ID}" STREQUAL "Clang")
      # From what I can tell -fno-fast-math is only required for the sqrt in the multipole kernels - remove flag from other files
      # -DSTRICT_ANSI__ resolves the issue of clang trying to pull in float128 stuff in the standard libs for the GPU pass
      #set_source_files_properties(${cu_source_files} ${hydro_cu_source_files} PROPERTIES COMPILE_FLAGS " -xcuda -fno-fast-math -ffp-contract=fast --cuda-gpu-arch=${OCTOTIGER_CUDA_ARCH} -D__STRICT_ANSI__")
      if (OCTOTIGER_WITH_FAST_FP_CONTRACT)
        set_source_files_properties(${source_files} ${header_files} ${hydro_source_files} ${hydro_header_files} frontend/frontend-helper.cpp PROPERTIES COMPILE_FLAGS " ${OCTOTIGER_ARCH_FLAG} -x c++")
        set_source_files_properties(${hydro_cu_source_files} ${cu_source_files} src/monopole_interactions/monopole_kernel_interface.cpp
          src/unitiger/hydro_impl/hydro_kernel_interface.cpp PROPERTIES COMPILE_FLAGS " -xcuda -fno-fast-math -ffp-contract=fast ${OCTOTIGER_ARCH_FLAG} --cuda-gpu-arch=${OCTOTIGER_CUDA_ARCH} -D__STRICT_ANSI__")
        #-fassociative-math  kills it?
        set_source_files_properties(src/multipole_interactions/multipole_kernel_interface.cpp PROPERTIES COMPILE_FLAGS " -xcuda -fno-fast-math -ffp-contract=fast ${OCTOTIGER_ARCH_FLAG} --cuda-gpu-arch=${OCTOTIGER_CUDA_ARCH} -D__STRICT_ANSI__")
        set_source_files_properties(src/multipole_interactions/monopole_kernel_interface.cpp PROPERTIES COMPILE_FLAGS " -xcuda -fno-fast-math -ffp-contract=fast ${OCTOTIGER_ARCH_FLAG} --cuda-gpu-arch=${OCTOTIGER_CUDA_ARCH} -D__STRICT_ANSI__")
        # hydro needs no assiociate math
        set_source_files_properties(src/unitiger/hydro_impl/hydro_kernel_interface.cpp PROPERTIES COMPILE_FLAGS " -xcuda -fno-fast-math -ffp-contract=fast ${OCTOTIGER_ARCH_FLAG} --cuda-gpu-arch=${OCTOTIGER_CUDA_ARCH} -D__STRICT_ANSI__")
      else()
        set_source_files_properties(${source_files} ${header_files} ${hydro_source_files} ${hydro_header_files} frontend/frontend-helper.cpp PROPERTIES COMPILE_FLAGS " ${OCTOTIGER_ARCH_FLAG} -x c++")
        set_source_files_properties(${hydro_cu_source_files} ${cu_source_files} src/monopole_interactions/monopole_kernel_interface.cpp
        src/unitiger/hydro_impl/hydro_kernel_interface.cpp PROPERTIES COMPILE_FLAGS " -xcuda -fno-fast-math -ffp-contract=off ${OCTOTIGER_ARCH_FLAG} --cuda-gpu-arch=${OCTOTIGER_CUDA_ARCH} -D__STRICT_ANSI__")
        #-fassociative-math  kills it?
        set_source_files_properties(src/multipole_interactions/multipole_kernel_interface.cpp PROPERTIES COMPILE_FLAGS " -xcuda -fno-fast-math -ffp-contract=off ${OCTOTIGER_ARCH_FLAG} --cuda-gpu-arch=${OCTOTIGER_CUDA_ARCH} -D__STRICT_ANSI__")
        set_source_files_properties(src/multipole_interactions/monopole_kernel_interface.cpp PROPERTIES COMPILE_FLAGS " -xcuda -fno-fast-math -ffp-contract=off ${OCTOTIGER_ARCH_FLAG} --cuda-gpu-arch=${OCTOTIGER_CUDA_ARCH} -D__STRICT_ANSI__")
        # hydro needs no assiociate math
        set_source_files_properties(src/unitiger/hydro_impl/hydro_kernel_interface.cpp PROPERTIES COMPILE_FLAGS " -xcuda -fno-fast-math -ffp-contract=off ${OCTOTIGER_ARCH_FLAG} --cuda-gpu-arch=${OCTOTIGER_CUDA_ARCH} -D__STRICT_ANSI__")
      endif()

    else()
      # Using different branches for the fp_contract setting as just setting the flags within the strings below did not work.
      # Just setting the fp_contract options as a string did not get picked up by CMAKE once the option changes, resulting in it reusing the cached object files instead of rebuilding it (until one manually deletes the cache..)
      if (OCTOTIGER_WITH_FAST_FP_CONTRACT)
        set_source_files_properties(${cu_source_files} ${hydro_cu_source_files} src/unitiger/hydro_impl/hydro_kernel_interface.cpp src/multipole_interactions/multipole_kernel_interface.cpp src/monopole_interactions/monopole_kernel_interface.cpp PROPERTIES LANGUAGE CUDA)
        set_source_files_properties(${source_files} ${header_files} PROPERTIES COMPILE_FLAGS " -expt-relaxed-constexpr")
        set_source_files_properties(${hydro_cu_source_files} ${cu_source_files} PROPERTIES COMPILE_FLAGS "--ftz=true --prec-div=false --prec-sqrt=false --fmad=true --expt-extended-lambda -expt-relaxed-constexpr -Xptxas=-v -Xcompiler=${OCTOTIGER_ARCH_FLAG},-ffp-contract=fast")
        set_source_files_properties(src/unitiger/hydro_impl/hydro_kernel_interface.cpp PROPERTIES COMPILE_FLAGS " --ftz=true --prec-div=false --prec-sqrt=false --fmad=true --expt-extended-lambda -expt-relaxed-constexpr -Xptxas=-v -Xcompiler=${OCTOTIGER_ARCH_FLAG},-ffp-contract=fast")
        set_source_files_properties(src/multipole_interactions/multipole_kernel_interface.cpp PROPERTIES COMPILE_FLAGS " --ftz=true --prec-div=false --prec-sqrt=false --fmad=true --expt-extended-lambda -expt-relaxed-constexpr -Xptxas=-v -Xcompiler=${OCTOTIGER_ARCH_FLAG},-ffp-contract=fast")
        set_source_files_properties(src/monopole_interactions/monopole_kernel_interface.cpp PROPERTIES COMPILE_FLAGS " --ftz=true --prec-div=false --prec-sqrt=false --fmad=true --expt-extended-lambda -expt-relaxed-constexpr -Xptxas=-v -Xcompiler=${OCTOTIGER_ARCH_FLAG},-ffp-contract=fast")
      else()
        set_source_files_properties(${cu_source_files} ${hydro_cu_source_files} src/unitiger/hydro_impl/hydro_kernel_interface.cpp src/multipole_interactions/multipole_kernel_interface.cpp src/monopole_interactions/monopole_kernel_interface.cpp PROPERTIES LANGUAGE CUDA)
        set_source_files_properties(${source_files} ${header_files} PROPERTIES COMPILE_FLAGS " -expt-relaxed-constexpr")
        set_source_files_properties(${hydro_cu_source_files} ${cu_source_files} PROPERTIES COMPILE_FLAGS "--ftz=true --prec-div=false --prec-sqrt=false --fmad=false --expt-extended-lambda -expt-relaxed-constexpr -Xptxas=-v -Xcompiler=${OCTOTIGER_ARCH_FLAG},-ffp-contract=off")
        set_source_files_properties(src/unitiger/hydro_impl/hydro_kernel_interface.cpp PROPERTIES COMPILE_FLAGS " --ftz=true --prec-div=false --prec-sqrt=false --fmad=false --expt-extended-lambda -expt-relaxed-constexpr -Xptxas=-v -Xcompiler=${OCTOTIGER_ARCH_FLAG},-ffp-contract=off")
        set_source_files_properties(src/multipole_interactions/multipole_kernel_interface.cpp PROPERTIES COMPILE_FLAGS " --ftz=true --prec-div=false --prec-sqrt=false --fmad=false --expt-extended-lambda -expt-relaxed-constexpr -Xptxas=-v -Xcompiler=${OCTOTIGER_ARCH_FLAG},-ffp-contract=off")
        set_source_files_properties(src/monopole_interactions/monopole_kernel_interface.cpp PROPERTIES COMPILE_FLAGS " --ftz=true --prec-div=false --prec-sqrt=false --fmad=false --expt-extended-lambda -expt-relaxed-constexpr -Xptxas=-v -Xcompiler=${OCTOTIGER_ARCH_FLAG},-ffp-contract=off")
      endif()
    endif()
  endif()
else()
  if (OCTOTIGER_WITH_FAST_FP_CONTRACT)
        set_source_files_properties(src/unitiger/hydro_impl/hydro_kernel_interface.cpp PROPERTIES COMPILE_FLAGS "-ffp-contract=fast")
  else()
        set_source_files_properties(src/unitiger/hydro_impl/hydro_kernel_interface.cpp PROPERTIES COMPILE_FLAGS "-ffp-contract=off")
  endif()
endif()

# The WD initializer and conservative grid update contain cancellation-sensitive
# arithmetic. Keep their evaluation order and finite-value checks intact, even
# when fast math or FMA is enabled for the separate compute kernels.
function(octotiger_require_strict_fp)
  if(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang|IntelLLVM)$")
    set_property(SOURCE ${ARGN} APPEND PROPERTY COMPILE_OPTIONS
      -fno-fast-math -ffp-contract=off)
  endif()
endfunction()
octotiger_require_strict_fp(
  src/grid.cpp
  src/problem.cpp
  src/pan_projection.cpp
  src/pan_octree.cpp
  src/test_problems/wd_equilibrium.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|IntelLLVM")
  set_property(SOURCE src/hanawa_sources.cpp APPEND PROPERTY COMPILE_OPTIONS -fopenmp-simd ${OCTOTIGER_ARCH_FLAG})
endif()

# Hydro library
add_hpx_library(
  hydrolib
  DEPENDENCIES
    optionslib
    ${hydro_dependencies}
  SOURCES
    ${hydro_source_files}
  HEADERS
    ${hydro_header_files}
)

if(OCTOTIGER_WITH_KOKKOS)
  # Deal with the incompatibility of Kokkos+Cuda and Vc, HPX actions and general constexpr problems
  set(host_only_source_files
    # Source files that need Vc
    src/compute_factor.cpp
    src/roe.cpp
    src/common_kernel/interactions_iterators.cpp
    src/monopole_interactions/legacy/p2m_cpu_kernel.cpp
    src/monopole_interactions/legacy/p2m_interaction_interface.cpp
    src/monopole_interactions/legacy/p2p_cpu_kernel.cpp
    src/monopole_interactions/legacy/monopole_interaction_interface.cpp
    src/multipole_interactions/legacy/multipole_cpu_kernel.cpp
    src/multipole_interactions/legacy/multipole_interaction_interface.cpp
    src/unitiger/hydro_impl/hydro_boundary_exchange_vc.cpp
    # Quadmath
    src/test_problems/blast/sedov.cpp
    src/test_problems/blast/sedovf_c.cpp

    # Other reasons for host-only compilation (hpx actions)
    src/grid.cpp
    src/grid_fmm.cpp
    src/grid_output.cpp
    src/grid_scf.cpp 
    src/node_client.cpp
    src/node_location.cpp
    src/node_registry.cpp
    src/node_server.cpp
    src/node_server_actions_1.cpp
    src/node_server_actions_2.cpp
    src/node_server_actions_3.cpp
    src/physcon.cpp 
    src/io/silo_out.cpp
    src/io/silo_in.cpp
    src/radiation/rad_grid.cpp
    frontend/frontend-helper.cpp

    src/eos.cpp
    src/util.cpp
    

    #misc
    src/cuda_util/cuda_scheduler.cpp
    src/unitiger/hydro_impl/hydro_cuda_interface.cpp
    src/unitiger/hydro_impl/ppm4_cuda_interface.cpp
  )
  set(host_only_header_files
    octotiger/simd_legacy.hpp
    octotiger/common_kernel/kernel_simd_types.hpp
  )
  message(INFO " Host-only list set!")
  # A device-enabled Kokkos compiler needs the host-only translation-unit
  # workaround. A CPU Kokkos toolchain uses its normal C++ compiler and HPX.
  if(Kokkos_ENABLE_CUDA OR Kokkos_ENABLE_HIP OR Kokkos_ENABLE_SYCL)
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
      set_source_files_properties(${host_only_source_files} ${host_only_header_files} PROPERTIES COMPILE_FLAGS " -isystem ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES} --host-only")
    endif()
    foreach(target optionslib octolib hydrolib)
      target_compile_definitions(${target} PUBLIC HPX_WITH_CUDA)
    endforeach()
  endif()

  foreach(target optionslib octolib hydrolib)
    target_compile_definitions(${target} PUBLIC OCTOTIGER_HAVE_KOKKOS)
  endforeach()

  if(OCTOTIGER_WITH_MONOPOLE_HOST_HPX_EXECUTOR)
    target_compile_definitions(octolib PUBLIC OCTOTIGER_MONOPOLE_HOST_HPX_EXECUTOR)
  endif()
  if(OCTOTIGER_WITH_MULTIPOLE_HOST_HPX_EXECUTOR)
    target_compile_definitions(octolib PUBLIC OCTOTIGER_MULTIPOLE_HOST_HPX_EXECUTOR)
  endif()
  if(OCTOTIGER_WITH_HYDRO_HOST_HPX_EXECUTOR)
    target_compile_definitions(hydrolib PUBLIC OCTOTIGER_HYDRO_HOST_HPX_EXECUTOR)
  endif()
endif()


# Enable exported functions
#target_compile_definitions(octolib PRIVATE OCTOTIGER_EXPORTS)
# Header files
#set_property(TARGET octolib PROPERTY FOLDER "Octo-Tiger")

# add octotiger/* to compiler search path
target_include_directories(optionslib PUBLIC ${PROJECT_SOURCE_DIR})
target_include_directories(octolib PUBLIC ${PROJECT_SOURCE_DIR})
target_include_directories(hydrolib PUBLIC ${PROJECT_SOURCE_DIR})

# Octo-Tiger executable
add_hpx_executable(
  octotiger
  DEPENDENCIES
    optionslib
    hydrolib
    octolib
    Boost::boost
    Boost::program_options
  SOURCES
    frontend/main.cpp
    frontend/frontend-helper.cpp
    frontend/init_methods.cpp
)
set_property(TARGET octotiger PROPERTY FOLDER "Octo-Tiger")

if(OCTOTIGER_WITH_CUDA)
  target_compile_definitions(octotiger PUBLIC OCTOTIGER_HAVE_CUDA)
  target_sources(octolib PRIVATE src/hanawa_sources_cuda.cu src/hanawa_cuda_interface.cpp)
endif()
if(OCTOTIGER_WITH_HIP)
  target_compile_definitions(octotiger PUBLIC OCTOTIGER_HAVE_HIP)
endif()
if(OCTOTIGER_WITH_KOKKOS)
  target_compile_definitions(octotiger PUBLIC OCTOTIGER_HAVE_KOKKOS)
endif()

# Unitiger executable
add_library(unitiger_pan_dg STATIC src/pan_projection.cpp src/unitiger/pan_dg_cpu.cpp src/unitiger/pan_dg_oe.cpp
  src/unitiger/pan_dg_gravity.cpp src/unitiger/pan_dg_gravity_cpu.cpp src/unitiger/pan_dg_poisson.cpp)
set_target_properties(unitiger_pan_dg PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(unitiger_pan_dg PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_features(unitiger_pan_dg PUBLIC cxx_std_17)
find_package(OpenMP QUIET COMPONENTS CXX)
if(OpenMP_CXX_FOUND)
  target_link_libraries(unitiger_pan_dg PUBLIC OpenMP::OpenMP_CXX)
endif()
if(OCTOTIGER_WITH_CUDA OR OCTOTIGER_WITH_PAN_CUDA)
  set(pan_cuda_sources src/unitiger/pan_dg_cuda.cpp src/unitiger/pan_dg_gravity_cuda.cpp src/unitiger/pan_linear_cuda.cpp)
  if(OCTOTIGER_WITH_MULTIGRID_GRAVITY)
    list(APPEND pan_cuda_sources src/unitiger/pan_octree_oe_cuda.cpp)
  endif()
  target_sources(unitiger_pan_dg PRIVATE ${pan_cuda_sources})
  if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND NOT CMAKE_CUDA_COMPILER_LOADED)
    set_property(SOURCE ${pan_cuda_sources} APPEND PROPERTY COMPILE_OPTIONS
      -x cuda --cuda-gpu-arch=${OCTOTIGER_CUDA_ARCH})
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(unitiger_pan_dg PRIVATE CUDA::cudart)
  else()
    set_source_files_properties(${pan_cuda_sources} PROPERTIES LANGUAGE CUDA)
    if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
      target_compile_options(unitiger_pan_dg PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;--fmad=$<IF:$<BOOL:${OCTOTIGER_WITH_FAST_FP_CONTRACT}>,true,false>>")
    endif()
  endif()
  target_compile_definitions(unitiger_pan_dg PRIVATE OCTOTIGER_HAVE_CUDA)
  set_property(SOURCE src/unitiger/pan_dg_driver.cpp APPEND PROPERTY COMPILE_DEFINITIONS OCTOTIGER_HAVE_CUDA)
  if(OCTOTIGER_WITH_CUDA)
    target_compile_definitions(unitiger_pan_dg INTERFACE OCTOTIGER_HAVE_CUDA)
  endif()
  set_property(TARGET unitiger_pan_dg PROPERTY CUDA_STANDARD ${OCTOTIGER_CXX_STANDARD})
endif()
add_hpx_executable(
  unitiger
  DEPENDENCIES
    Silo::silo hydrolib octolib unitiger_pan_dg
  SOURCES
    src/unitiger/main.cpp
    src/unitiger/pan_dg_driver.cpp
  HEADERS
    ${hydro_header_files}
)
set_property(TARGET octotiger PROPERTY FOLDER "Octo-Tiger")

foreach(target octotiger unitiger)
  target_link_libraries(${target} PRIVATE octotiger_stacktrace)
  set_target_properties(${target} PROPERTIES ENABLE_EXPORTS ON)
endforeach()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  foreach(target optionslib octolib hydrolib)
    target_compile_options(${target} PRIVATE
      "$<$<COMPILE_LANGUAGE:CXX>:-fno-omit-frame-pointer>")
  endforeach()
endif()

# Select the host ISA for the packed PPM Riemann solver even in CPU-only builds.
separate_arguments(octotiger_host_arch_options NATIVE_COMMAND "${OCTOTIGER_ARCH_FLAG}")
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|IntelLLVM")
  target_compile_options(unitiger_pan_dg PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:${octotiger_host_arch_options};-fno-fast-math;-ffp-contract=$<IF:$<BOOL:${OCTOTIGER_WITH_FAST_FP_CONTRACT}>,fast,off>>")
endif()
if(NOT OCTOTIGER_WITH_KOKKOS AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|IntelLLVM")
  set_property(SOURCE src/unitiger/ppm4_cpu.cpp APPEND PROPERTY COMPILE_OPTIONS ${octotiger_host_arch_options})
endif()

# Kokkos consumers need the requested host architecture flags too.
# Clang CUDA and SYCL use CXX sources for both their host and device passes.
if(OCTOTIGER_WITH_KOKKOS)
  foreach(target optionslib octolib hydrolib octotiger unitiger)
    target_compile_options(${target} PRIVATE
      "$<$<COMPILE_LANGUAGE:CXX>:${octotiger_host_arch_options}>")
  endforeach()
endif()

# Use the same arithmetic policy throughout CPU-only solver builds. Fast math
# can reassociate cold-EOS and gravity-energy subtractions and discard finite
# checks. Keep accelerator kernel policies separate; FMA is an explicit choice.
if(OCTOTIGER_WITH_FAST_FP_CONTRACT)
  set(octotiger_host_fp_contract fast)
else()
  set(octotiger_host_fp_contract off)
endif()
# The host PPM4 kernel is also callable in accelerator-enabled builds.
if(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang|IntelLLVM)$")
  set_property(SOURCE src/unitiger/ppm4_cpu.cpp APPEND PROPERTY COMPILE_OPTIONS
    -fno-fast-math -ffp-contract=${octotiger_host_fp_contract})
endif()
set(octotiger_strict_cpu_fp OFF)
if(NOT OCTOTIGER_WITH_CUDA AND NOT OCTOTIGER_WITH_HIP AND
   NOT Kokkos_ENABLE_CUDA AND NOT Kokkos_ENABLE_HIP AND NOT Kokkos_ENABLE_SYCL AND
   CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang|IntelLLVM)$")
  set(octotiger_strict_cpu_fp ON)
  foreach(target octolib hydrolib)
    target_compile_options(${target} PRIVATE
      "$<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math;-ffp-contract=${octotiger_host_fp_contract}>")
  endforeach()
endif()

if(MSVC)
  # Enable solution folders for MSVC
  set_property(GLOBAL PROPERTY USE_FOLDERS ON)
  set_property(DIRECTORY ${PROJECT_SOURCE_DIR} PROPERTY
    VS_STARTUP_PROJECT octotiger)

  string(REPLACE "/" "\\" SILO_ROOTPATH ${Silo_DIR})
  string(REPLACE "/lib/cmake/HPX" "" HPX_ROOTPATH ${HPX_DIR})
  string(REPLACE "/" "\\" HPX_ROOTPATH ${HPX_ROOTPATH})
  add_custom_command(TARGET octotiger PRE_BUILD
    COMMAND xcopy /D /Y ${SILO_ROOTPATH}\\SiloWindows\\MSVC2012\\x64\\Release\\*.dll $(TargetDir)
    COMMAND xcopy /D /Y ${HPX_ROOTPATH}\\$(Configuration)\\bin\\*.dll $(TargetDir)
    COMMENT "Copying files from Silo and HPX for $(Configuration) configuration")

  target_compile_definitions(octolib PUBLIC
    _USE_MATH_DEFINES
    NOMINMAX
    _CRT_SECURE_NO_WARNINGS
    __restrict__=__restrict
    _ENABLE_EXTENDED_ALIGNED_STORAGE)

  set(MSVC_WARNING_SILENCERS
    /wd4018
    /wd4068 # unknown pragma
    /wd4146
    /wd4244
    /wd4267
    /wd4334
    /wd4521
    /wd4800
    /wd4996
  )
  target_compile_options(octolib PUBLIC ${MSVC_WARNING_SILENCERS})
  # HACK: Silencing warnings in octolib does not propagate to Octo-Tiger. No clue why.
  target_compile_options(octotiger PRIVATE ${MSVC_WARNING_SILENCERS})

  target_compile_options(octolib PUBLIC /EHsc)

else()
  if(NOT OCTOTIGER_WITH_CUDA)
    if(${CMAKE_CXX_COMPILER_ID} STREQUAL GNU)
      target_compile_options(octolib PRIVATE
        -Wno-ignored-attributes -Wno-attributes -Wno-deprecated-declarations
        -Wno-unused-result -Wno-write-strings)
      if(NOT octotiger_strict_cpu_fp)
        target_compile_options(octolib PRIVATE -ffast-math)
      endif()
      target_compile_options(unitiger PRIVATE
        -Wno-ignored-attributes -Wno-attributes -Wno-deprecated-declarations
        -Wno-unused-result -ffast-math -Wno-write-strings)
    elseif(${CMAKE_CXX_COMPILER_ID} STREQUAL Intel)
        #set(CMAKE_CXX_FLAGS_RELEASE "-Ofast -ipo -Wunused-result ")
        #set(CMAKE_EXE_LINKER_FLAGS_RELEASE "-Ofast -ipo")
        target_compile_options(octolib -Wno-attributes -Wno-deprecated)
    endif()
  endif()
endif()

# Vc can't be removed yet, compute_multipoles and compute_expansions still require it
if(OCTOTIGER_WITH_Vc)
  #find_package(Vc REQUIRED)

  target_compile_definitions(octolib PUBLIC
    OCTOTIGER_HAVE_VC
    # Need serialization support from HPX
    # This just spits out lots of warnings
  )
  target_compile_definitions(hydrolib PUBLIC
    OCTOTIGER_HAVE_VC
    # Need serialization support from HPX
    # This just spits out lots of warnings
  )
  if (OCTOTIGER_WITH_LEGACY_Vc)
     target_compile_definitions(octolib PUBLIC OCTOTIGER_LEGACY_VC
       # Need serialization support from HPX
       # This just spits out lots of warnings
       HPX_HAVE_DATAPAR
       HPX_HAVE_DATAPAR_VC 
     )
  endif()
else()
  message(WARNING " Currently Vc can only be partially turned off! Two methods in octolib still require Vc. Turning of Vc support for all other kernels now...")
endif()

if(OCTOTIGER_WITH_Vc AND USE_AVX512 AND OCTOTIGER_WITH_AVX512)
  if(MSVC)
    target_compile_options(octolib PRIVATE /arch:AVX512)
  else()
    target_compile_options(octolib PRIVATE -mavx512f)
  endif()
  message(STATUS "Enabled AVX512 compile options")
  set(OCTOTIGER_WITH_AVX OFF CACHE BOOL "" FORCE)
  set(OCTOTIGER_WITH_AVX2 OFF CACHE BOOL "" FORCE)
elseif(OCTOTIGER_WITH_Vc AND USE_AVX2 AND OCTOTIGER_WITH_AVX2)
  if(MSVC)
    target_compile_options(octolib PRIVATE /arch:AVX2)
  else()
    target_compile_options(octolib PRIVATE -mavx2)
  endif()
  message(STATUS "Enabled AVX2 compile options")
  set(OCTOTIGER_WITH_AVX OFF CACHE BOOL "" FORCE)
  set(OCTOTIGER_WITH_AVX512 OFF CACHE BOOL "" FORCE)
elseif(OCTOTIGER_WITH_Vc AND USE_AVX AND OCTOTIGER_WITH_AVX)
  if(MSVC)
    target_compile_options(octolib PRIVATE /arch:AVX)
  else()
    target_compile_options(octolib PRIVATE -mavx)
  endif()
  message(STATUS "Enabled AVX compile options")
  set(OCTOTIGER_WITH_AVX2 OFF CACHE BOOL "" FORCE)
  set(OCTOTIGER_WITH_AVX512 OFF CACHE BOOL "" FORCE)
endif()

# Intel GPU workarounds...
if(OCTOTIGER_WITH_INTEL_GPU_WORKAROUND)
  message(WARNING " Compiling with SYCL Intel GPU workaround (might cause cleanup segfaults when using the SYCL CUDA backend)")
  target_compile_definitions(octolib PUBLIC OCTOTIGER_HAVE_INTEL_GPU_WORKAROUND)
  target_compile_definitions(hydrolib PUBLIC OCTOTIGER_HAVE_INTEL_GPU_WORKAROUND)
endif()

# Handle CUDA
if(OCTOTIGER_WITH_CUDA)
  message(INFO " CUDA support is turned on!")
  target_compile_definitions(octolib PUBLIC OCTOTIGER_HAVE_CUDA)
  target_compile_definitions(hydrolib PUBLIC OCTOTIGER_HAVE_CUDA)

  #set_property(TARGET octolib PROPERTY CUDA_SEPARABLE_COMPILATION ON)
  #set_property(TARGET octolib PROPERTY INTERFACE_COMPILE_OPTIONS "${MY_CUDA_FLAGS}")
  #set_property(TARGET hydrolib PROPERTY CUDA_SEPARABLE_COMPILATION ON)
  #set_property(TARGET hydrolib PROPERTY INTERFACE_COMPILE_OPTIONS "${MY_CUDA_FLAGS}")
endif()
if(OCTOTIGER_WITH_HIP)
  message(INFO " HIP support is turned on!")
  message(WARNING " HIP support is still experimental! Do not use for productin runs (yet)")
  target_compile_definitions(octolib PUBLIC OCTOTIGER_HAVE_HIP)
  target_compile_definitions(hydrolib PUBLIC OCTOTIGER_HAVE_HIP)
endif()

# Utilized SIMD Library for the KOKKOS kernels
if (${OCTOTIGER_KOKKOS_SIMD_LIBRARY} STREQUAL KOKKOS)
  # Use this include when actively developing simd-math itself and the source changes often
  # You are responsible for checking out the simd-math source at the correct directory in this case
  #target_include_directories(octolib PUBLIC ${PROJECT_SOURCE_DIR}/../simd-math)
  message(INFO "Compiling with Kokkos SIMD! Path:")
  message(INFO ${kokkossimd_SOURCE_DIR})
  target_include_directories(octotiger PUBLIC ${kokkossimd_SOURCE_DIR})
  target_include_directories(optionslib PUBLIC ${kokkossimd_SOURCE_DIR})
  target_include_directories(hydrolib PUBLIC ${kokkossimd_SOURCE_DIR})
  target_include_directories(octolib PUBLIC ${kokkossimd_SOURCE_DIR})
elseif (${OCTOTIGER_KOKKOS_SIMD_LIBRARY} STREQUAL STD)
  message(INFO "Compiling with std::experimental::simd! Path:")
  # Handle use of STD EXPERIMENTAL SIMD
  target_compile_definitions(octotiger PUBLIC OCTOTIGER_HAVE_STD_EXPERIMENTAL_SIMD)
  target_compile_definitions(optionslib PUBLIC OCTOTIGER_HAVE_STD_EXPERIMENTAL_SIMD)
  target_compile_definitions(octolib PUBLIC OCTOTIGER_HAVE_STD_EXPERIMENTAL_SIMD)
  target_compile_definitions(hydrolib PUBLIC OCTOTIGER_HAVE_STD_EXPERIMENTAL_SIMD)
  target_include_directories(octotiger PUBLIC ${svesimd_SOURCE_DIR}/include)
  target_include_directories(optionslib PUBLIC ${svesimd_SOURCE_DIR}/include)
  target_include_directories(hydrolib PUBLIC ${svesimd_SOURCE_DIR}/include)
  target_include_directories(octolib PUBLIC ${svesimd_SOURCE_DIR}/include)
else()
  message(FATAL_ERROR "Invalid value for OCTOTIGER_KOKKOS_SIMD_LIBRARY! Choose one out of KOKKOS (for kokkos simd types) an STD (for std::experimental::simd)")
endif()

# Utilized KOKKOS SIMD extensions
if (${OCTOTIGER_KOKKOS_SIMD_EXTENSION} STREQUAL DISCOVER)
  message(STATUS "Automatic KOKKOS SIMD extension discovery is ON")
  target_compile_definitions(octotiger PUBLIC OCTOTIGER_KOKKOS_SIMD_AUTOMATIC_DISCOVERY)
  target_compile_definitions(optionslib PUBLIC OCTOTIGER_KOKKOS_SIMD_AUTOMATIC_DISCOVERY)
  target_compile_definitions(octolib PUBLIC OCTOTIGER_KOKKOS_SIMD_AUTOMATIC_DISCOVERY)
  target_compile_definitions(hydrolib PUBLIC OCTOTIGER_KOKKOS_SIMD_AUTOMATIC_DISCOVERY)
elseif(${OCTOTIGER_KOKKOS_SIMD_EXTENSION} STREQUAL AVX512)
  message(STATUS "KOKKOS SIMD extension manually set to AVX512")
  target_compile_definitions(octotiger PUBLIC OCTOTIGER_KOKKOS_SIMD_AVX512)
  target_compile_definitions(optionslib PUBLIC OCTOTIGER_KOKKOS_SIMD_AVX512)
  target_compile_definitions(octolib PUBLIC OCTOTIGER_KOKKOS_SIMD_AVX512)
  target_compile_definitions(hydrolib PUBLIC OCTOTIGER_KOKKOS_SIMD_AVX512)
elseif(${OCTOTIGER_KOKKOS_SIMD_EXTENSION} STREQUAL AVX)
  message(STATUS "KOKKOS SIMD extension manually set to AVX")
  target_compile_definitions(octotiger PUBLIC OCTOTIGER_KOKKOS_SIMD_AVX)
  target_compile_definitions(optionslib PUBLIC OCTOTIGER_KOKKOS_SIMD_AVX)
  target_compile_definitions(octolib PUBLIC OCTOTIGER_KOKKOS_SIMD_AVX)
  target_compile_definitions(hydrolib PUBLIC OCTOTIGER_KOKKOS_SIMD_AVX)
elseif(${OCTOTIGER_KOKKOS_SIMD_EXTENSION} STREQUAL VSX)
  message(STATUS "KOKKOS SIMD extension manually set to VSX")
  target_compile_definitions(octotiger PUBLIC OCTOTIGER_KOKKOS_SIMD_VSX)
  target_compile_definitions(optionslib PUBLIC OCTOTIGER_KOKKOS_SIMD_VSX)
  target_compile_definitions(octolib PUBLIC OCTOTIGER_KOKKOS_SIMD_VSX)
  target_compile_definitions(hydrolib PUBLIC OCTOTIGER_KOKKOS_SIMD_VSX)
elseif(${OCTOTIGER_KOKKOS_SIMD_EXTENSION} STREQUAL NEON)
  message(STATUS "KOKKOS SIMD extension manually set to NEON")
  target_compile_definitions(octotiger PUBLIC OCTOTIGER_KOKKOS_SIMD_NEON)
  target_compile_definitions(optionslib PUBLIC OCTOTIGER_KOKKOS_SIMD_NEON)
  target_compile_definitions(octolib PUBLIC OCTOTIGER_KOKKOS_SIMD_NEON)
  target_compile_definitions(hydrolib PUBLIC OCTOTIGER_KOKKOS_SIMD_NEON)
elseif(${OCTOTIGER_KOKKOS_SIMD_EXTENSION} STREQUAL SVE)
  message(STATUS "KOKKOS SIMD extension manually set to SVE")
  target_compile_definitions(octotiger PUBLIC OCTOTIGER_KOKKOS_SIMD_SVE)
  target_compile_definitions(optionslib PUBLIC OCTOTIGER_KOKKOS_SIMD_SVE)
  target_compile_definitions(octolib PUBLIC OCTOTIGER_KOKKOS_SIMD_SVE)
  target_compile_definitions(hydrolib PUBLIC OCTOTIGER_KOKKOS_SIMD_SVE)
  if (${OCTOTIGER_KOKKOS_SIMD_LIBRARY} STREQUAL STD)
    if(OCTOTIGER_WITH_CXX17)
      message(FATAL_ERROR "SVE builds with std::experimental::simd require C++20. Please set OCTOTIGER_WITH_CXX20=ON")
    endif()
    target_compile_definitions(octotiger PUBLIC SVE_LEN=${OCTOTIGER_SVE_LEN})
    target_compile_definitions(optionslib PUBLIC SVE_LEN=${OCTOTIGER_SVE_LEN})
    target_compile_definitions(octolib PUBLIC SVE_LEN=${OCTOTIGER_SVE_LEN})
    target_compile_definitions(hydrolib PUBLIC SVE_LEN=${OCTOTIGER_SVE_LEN})
    target_compile_options(hydrolib PUBLIC "-msve-vector-bits=${OCTOTIGER_SVE_LEN}")
    target_compile_options(octolib PUBLIC "-msve-vector-bits=${OCTOTIGER_SVE_LEN}")
    target_compile_options(optionslib PUBLIC "-msve-vector-bits=${OCTOTIGER_SVE_LEN}")
    target_compile_options(octotiger PUBLIC "-msve-vector-bits=${OCTOTIGER_SVE_LEN}")
  endif()
elseif(${OCTOTIGER_KOKKOS_SIMD_EXTENSION} STREQUAL SCALAR)
  message(STATUS "KOKKOS SIMD extension manually set to SCALAR (SIMD is OFF)")
  target_compile_definitions(octotiger PUBLIC OCTOTIGER_KOKKOS_SIMD_SCALAR)
  target_compile_definitions(optionslib PUBLIC OCTOTIGER_KOKKOS_SIMD_SCALAR)
  target_compile_definitions(octolib PUBLIC OCTOTIGER_KOKKOS_SIMD_SCALAR)
  target_compile_definitions(hydrolib PUBLIC OCTOTIGER_KOKKOS_SIMD_SCALAR)
else()
  message(FATAL_ERROR "Invalid value for OCTOTIGER_KOKKOS_SIMD_EXTENSION! Choose one out of DISCOVER AVX512 AVX VSX SVE NEON SCALAR")
endif()

# Handle other options
if(OCTOTIGER_WITH_GRAV_PAR)
  target_compile_definitions(octolib PUBLIC OCTOTIGER_HAVE_GRAV_PAR)
endif()

if(OCTOTIGER_WITH_RADIATION)
  target_compile_definitions(octolib PUBLIC OCTOTIGER_HAVE_RADIATION)
endif()


# Grid size
message(STATUS "Octo-Tiger grid size: ${OCTOTIGER_WITH_GRIDDIM}")
target_compile_definitions(optionslib PUBLIC OCTOTIGER_GRIDDIM=${OCTOTIGER_WITH_GRIDDIM})
target_compile_definitions(octolib PUBLIC OCTOTIGER_GRIDDIM=${OCTOTIGER_WITH_GRIDDIM})
target_compile_definitions(hydrolib PUBLIC OCTOTIGER_GRIDDIM=${OCTOTIGER_WITH_GRIDDIM})

# Kokkos HPX backend task configuration
# i.e. Tasks per kernel invocation
message(STATUS "Octo-Tiger Kokkos-HPX number of Multipole tasks: ${OCTOTIGER_WITH_KOKKOS_MULTIPOLE_TASKS}")
target_compile_definitions(optionslib PUBLIC OCTOTIGER_KOKKOS_MULTIPOLE_TASKS=${OCTOTIGER_WITH_KOKKOS_MULTIPOLE_TASKS})
target_compile_definitions(octolib PUBLIC OCTOTIGER_KOKKOS_MULTIPOLE_TASKS=${OCTOTIGER_WITH_KOKKOS_MULTIPOLE_TASKS})
target_compile_definitions(hydrolib PUBLIC OCTOTIGER_KOKKOS_MULTIPOLE_TASKS=${OCTOTIGER_WITH_KOKKOS_MULTIPOLE_TASKS})
message(STATUS "Octo-Tiger Kokkos-HPX number of Monopole tasks: ${OCTOTIGER_WITH_KOKKOS_MONOPOLE_TASKS}")
target_compile_definitions(optionslib PUBLIC OCTOTIGER_KOKKOS_MONOPOLE_TASKS=${OCTOTIGER_WITH_KOKKOS_MONOPOLE_TASKS})
target_compile_definitions(octolib PUBLIC OCTOTIGER_KOKKOS_MONOPOLE_TASKS=${OCTOTIGER_WITH_KOKKOS_MONOPOLE_TASKS})
target_compile_definitions(hydrolib PUBLIC OCTOTIGER_KOKKOS_MONOPOLE_TASKS=${OCTOTIGER_WITH_KOKKOS_MONOPOLE_TASKS})
message(STATUS "Octo-Tiger Kokkos-HPX number of Hydro tasks: ${OCTOTIGER_WITH_KOKKOS_HYDRO_TASKS}")
target_compile_definitions(optionslib PUBLIC OCTOTIGER_KOKKOS_HYDRO_TASKS=${OCTOTIGER_WITH_KOKKOS_HYDRO_TASKS})
target_compile_definitions(octolib PUBLIC OCTOTIGER_KOKKOS_HYDRO_TASKS=${OCTOTIGER_WITH_KOKKOS_HYDRO_TASKS})
target_compile_definitions(hydrolib PUBLIC OCTOTIGER_KOKKOS_HYDRO_TASKS=${OCTOTIGER_WITH_KOKKOS_HYDRO_TASKS})
if (NOT OCTOTIGER_WITH_MULTIPOLE_HOST_HPX_EXECUTOR)
  if (${OCTOTIGER_WITH_KOKKOS_MULTIPOLE_TASKS} GREATER 1)
    message(FATAL_ERROR "Use OCTOTIGER_WITH_MULTIPOLE_HOST_HPX_EXECUTOR when using OCTOTIGER_WITH_KOKKOS_MULTIPOLE_TASKS > 1")
  endif()
  message(STATUS "Octo-Tiger will use Kokkos Serial Execution Space for (Kokkos CPU) Multipole kernels!")
else()
  message(STATUS "Octo-Tiger will use Kokkos HPX Execution Space for (Kokkos CPU) Multipole kernels!")
endif()
if (NOT OCTOTIGER_WITH_MONOPOLE_HOST_HPX_EXECUTOR)
  if (${OCTOTIGER_WITH_KOKKOS_MONOPOLE_TASKS} GREATER 1)
    message(FATAL_ERROR "Use OCTOTIGER_WITH_MONOPOLE_HOST_HPX_EXECUTOR when using OCTOTIGER_WITH_KOKKOS_MONOPOLE_TASKS > 1")
  endif()
  message(STATUS "Octo-Tiger will use Kokkos Serial Execution Space for (Kokkos CPU) Monopole kernels!")
else()
  message(STATUS "Octo-Tiger will use Kokkos HPX Execution Space for (Kokkos CPU) Monopole kernels!")
endif()
if (NOT OCTOTIGER_WITH_HYDRO_HOST_HPX_EXECUTOR)
  if (${OCTOTIGER_WITH_KOKKOS_HYDRO_TASKS} GREATER 1)
    message(FATAL_ERROR "Use OCTOTIGER_WITH_HYDRO_HOST_HPX_EXECUTOR when using OCTOTIGER_WITH_KOKKOS_HYDRO_TASKS > 1")
  endif()
  message(STATUS "Octo-Tiger will use Kokkos Serial Execution Space for (Kokkos CPU) Hydro kernels!")
else()
  message(STATUS "Octo-Tiger will use Kokkos HPX Execution Space for (Kokkos CPU) Hydro kernels!")
endif()

# Interaction list disabled?
if(OCTOTIGER_WITH_UNBUFFERED_STDOUT)
  message(STATUS "Octo-Tiger: Using unbuffered stdout on all localities!")
  target_compile_definitions(octotiger PUBLIC OCTOTIGER_HAVE_UNBUFFERED_STDOUT)
endif()

# Interaction list disabled?
if(OCTOTIGER_DISABLE_ILIST)
  message(STATUS "Octo-Tiger: Interaction list is disabled -> hydro-only build!")
  target_compile_definitions(octotiger PUBLIC OCTOTIGER_DISABLE_ILIST)
  target_compile_definitions(optionslib PUBLIC OCTOTIGER_DISABLE_ILIST)
  target_compile_definitions(octolib PUBLIC OCTOTIGER_DISABLE_ILIST)
  target_compile_definitions(hydrolib PUBLIC OCTOTIGER_DISABLE_ILIST)
endif()

# Output which build flags we use
if (OCTOTIGER_WITH_FAST_FP_CONTRACT)
  message(INFO " Building with fp_contract=fast")
  target_compile_definitions(octotiger PUBLIC OCTOTIGER_HAVE_FAST_FP)
  target_compile_definitions(octolib PUBLIC OCTOTIGER_HAVE_FAST_FP)
  target_compile_definitions(hydrolib PUBLIC OCTOTIGER_HAVE_FAST_FP)
else()
  message(INFO " Building with fp_contract=off")
endif()



# Maximum allowed nf (for kernel optimizations)
message(STATUS "Octo-Tiger max nf: ${OCTOTIGER_WITH_MAX_NUMBER_FIELDS}")
target_compile_definitions(optionslib PUBLIC OCTOTIGER_MAX_NUMBER_FIELDS=${OCTOTIGER_WITH_MAX_NUMBER_FIELDS})
target_compile_definitions(octolib PUBLIC OCTOTIGER_MAX_NUMBER_FIELDS=${OCTOTIGER_WITH_MAX_NUMBER_FIELDS})
target_compile_definitions(hydrolib PUBLIC OCTOTIGER_MAX_NUMBER_FIELDS=${OCTOTIGER_WITH_MAX_NUMBER_FIELDS})

# Theta minimum
message(STATUS "Octo-Tiger minimal allowed theta: ${OCTOTIGER_THETA_MINIMUM}")
target_compile_definitions(optionslib PUBLIC OCTOTIGER_THETA_MINIMUM=${OCTOTIGER_THETA_MINIMUM})
target_compile_definitions(octolib PUBLIC OCTOTIGER_THETA_MINIMUM=${OCTOTIGER_THETA_MINIMUM})
target_compile_definitions(hydrolib PUBLIC OCTOTIGER_THETA_MINIMUM=${OCTOTIGER_THETA_MINIMUM})

# Blast test problem quad-precision float support
if(OCTOTIGER_WITH_BLAST_TEST)
  if ("${CMAKE_CXX_COMPILER_ID}" STREQUAL "Clang" AND NOT OCTOTIGER_WITH_BOOST_MULTIPRECISION)
    message(FATAL_ERROR "The BLAST test with Clang requires "
      "OCTOTIGER_WITH_BOOST_MULTIPRECISION=ON because quadmath is not bundled "
      "with Clang. Alternatively, set OCTOTIGER_WITH_BLAST_TEST=OFF.")
  endif()
  target_compile_definitions(octolib PUBLIC OCTOTIGER_HAVE_BLAST_TEST)
  set(blast_sources
    src/test_problems/blast/sedov.cpp
    src/test_problems/blast/sedovf_c.cpp
    )
  target_sources(octolib PRIVATE ${blast_sources})
  source_group(TREE ${PROJECT_SOURCE_DIR}
    PREFIX "Source Files" FILES ${blast_sources})

  if(OCTOTIGER_WITH_BOOST_MULTIPRECISION)
    target_compile_definitions(octolib PUBLIC
      OCTOTIGER_HAVE_BOOST_MULTIPRECISION)
    set(OCTOTIGER_WITH_QUADMATH OFF CACHE BOOL "" FORCE)

  elseif(OCTOTIGER_WITH_QUADMATH)
    # Check if on PowerPC with GCC <8
    if(CMAKE_SYSTEM_PROCESSOR STREQUAL "ppc64le" AND
      CMAKE_CXX_COMPILER_VERSION VERSION_LESS 8)
      message(FATAL_ERROR "GCC Quad-Precision Math Library is only available "
        "with GCC 8 and above on PowerPC")
    elseif(MSVC)
      message(FATAL_ERROR "GCC Quad-Precision Math Library is not available with MSVC")
    endif()
    target_compile_definitions(octolib PUBLIC OCTOTIGER_HAVE_QUADMATH)
    target_link_libraries(octolib PUBLIC quadmath)
    target_compile_definitions(unitiger PUBLIC OCTOTIGER_HAVE_QUADMATH)
    target_link_libraries(unitiger PUBLIC quadmath)

  else()
      message(FATAL_ERROR "Octo-Tiger with OCTOTIGER_WITH_BLAST_TEST=ON cannot "
        "be built without quadmath or Boost.Multiprecision")
  endif()
endif()

if(OCTOTIGER_WITH_DOCU)
  add_subdirectory(doc)    
endif()

find_package(Git)
if(GIT_FOUND)
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" "log" "--pretty=%H" "-1"
            "${PROJECT_SOURCE_DIR}"
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    OUTPUT_VARIABLE OCTOTIGER_WITH_GIT_COMMIT
    ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" "log" "--pretty=%s" "-1"
            "${PROJECT_SOURCE_DIR}"
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    OUTPUT_VARIABLE OCTOTIGER_WITH_GIT_COMMIT_MESSAGE
    ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" "status" "-s" 
            "${PROJECT_SOURCE_DIR}"
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    OUTPUT_VARIABLE OCTOTIGER_WITH_GIT_REPO_MODIFIED
    ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  message(INFO " Used Octo-Tiger commit: ${OCTOTIGER_WITH_GIT_COMMIT}")
  target_compile_definitions(octotiger PUBLIC -DOCTOTIGER_GIT_COMMIT_HASH="${OCTOTIGER_WITH_GIT_COMMIT}")
  target_compile_definitions(octotiger PUBLIC -DOCTOTIGER_GIT_COMMIT_MESSAGE="${OCTOTIGER_WITH_GIT_COMMIT_MESSAGE}")
  if (NOT ("${OCTOTIGER_WITH_GIT_REPO_MODIFIED}" STREQUAL ""))
    target_compile_definitions(octotiger PUBLIC -DOCTOTIGER_GIT_REPO_DIRTY)
  endif()
endif()

################################################################################
# Tool targets
################################################################################
add_subdirectory(tools)

################################################################################
# Tests
################################################################################
if(OCTOTIGER_WITH_SCF_TESTS)
  enable_testing()
  add_subdirectory(test_problems/scf)
endif()

if(OCTOTIGER_WITH_TESTS)
    enable_testing()

  add_subdirectory(test_problems/stacktrace)
  add_subdirectory(test_problems)
endif()

if(OCTOTIGER_WITH_MULTIGRID_GRAVITY)
  add_subdirectory(src/multigrid_gravity)
  target_compile_definitions(optionslib PUBLIC OCTOTIGER_HAVE_MULTIGRID_GRAVITY)
  target_sources(octolib PRIVATE src/node_multigrid_gravity.cpp src/node_multigrid_mpi.cpp)
  target_sources(octolib PRIVATE src/pan_octree.cpp src/pan_exchange.cpp src/pan_octree_oe.cpp
    src/pan_isolated_boundary.cpp src/pan_ldg_octree.cpp)
  target_link_libraries(octolib PUBLIC octotiger_multigrid_gravity PRIVATE unitiger_pan_dg)
  if(OCTOTIGER_WITH_CUDA OR OCTOTIGER_WITH_PAN_CUDA)
    target_compile_definitions(octolib PRIVATE OCTOTIGER_HAVE_PAN_CUDA)
    target_compile_definitions(optionslib PUBLIC OCTOTIGER_HAVE_PAN_CUDA)
  endif()
endif()

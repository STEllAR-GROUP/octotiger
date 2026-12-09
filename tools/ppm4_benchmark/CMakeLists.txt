cmake_minimum_required(VERSION 3.18)
project(ppm4_benchmark LANGUAGES CXX)
option(PPM4_BENCH_CUDA "Build the native CUDA timing path" OFF)
option(PPM4_BENCH_KOKKOS "Run CPU candidates with Octo-Tiger's Kokkos SIMD-math library" OFF)
set(PPM4_CPU_ARCH "-march=x86-64-v3" CACHE STRING "Host compiler architecture flag")
set(repo "${CMAKE_CURRENT_LIST_DIR}/../..")
add_executable(ppm4_benchmark main.cpp data.cpp cpu.cpp)
target_include_directories(ppm4_benchmark PRIVATE "${repo}")
target_compile_features(ppm4_benchmark PRIVATE cxx_std_17)
target_compile_options(ppm4_benchmark PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:${PPM4_CPU_ARCH};-ffp-contract=off>")
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 13.2
    AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 13.3)
  # GCC 13.2 miscompiles the original CPU reference's nested sweep at -O3.
  set_property(SOURCE cpu.cpp APPEND PROPERTY COMPILE_OPTIONS "$<$<CONFIG:Release>:-O2>")
endif()
if(PPM4_BENCH_KOKKOS)
  # The production SIMD selector includes HPX's host/device configuration.
  # Both dependencies are header-only for this block-level benchmark.
  find_path(PPM4_HPX_INCLUDE_DIR hpx/config/compiler_specific.hpp REQUIRED)
  find_path(PPM4_KOKKOS_SIMD_INCLUDE_DIR simd_common.hpp REQUIRED)
  set_property(SOURCE cpu.cpp APPEND PROPERTY INCLUDE_DIRECTORIES
    "${PPM4_HPX_INCLUDE_DIR}" "${PPM4_KOKKOS_SIMD_INCLUDE_DIR}")
  set_property(SOURCE cpu.cpp APPEND PROPERTY COMPILE_DEFINITIONS
    PPM4_BENCH_KOKKOS OCTOTIGER_HAVE_KOKKOS OCTOTIGER_KOKKOS_SIMD_AUTOMATIC_DISCOVERY)
endif()
if(PPM4_BENCH_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  set(kernel "${repo}/src/unitiger/hydro_impl/ppm4_cuda_kernel.cpp")
  set_source_files_properties("${kernel}" PROPERTIES LANGUAGE CUDA)
  target_sources(ppm4_benchmark PRIVATE cuda.cpp "${kernel}")
  target_compile_definitions(ppm4_benchmark PRIVATE PPM4_BENCH_CUDA OCTOTIGER_MAX_NUMBER_FIELDS=12)
  target_compile_options(ppm4_benchmark PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--expt-relaxed-constexpr>")
  set_target_properties(ppm4_benchmark PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  target_link_libraries(ppm4_benchmark PRIVATE CUDA::cudart)
endif()

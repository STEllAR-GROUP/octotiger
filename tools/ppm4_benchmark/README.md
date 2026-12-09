# PPM4 block benchmark

This benchmark calls the production CPU and CUDA block kernels on the same deterministic inputs. Each pass processes one batch of smooth rotating blocks and one batch with a rotating inclined discontinuity. Every block has 8³ active cells, three ghost layers and 12 conserved fields, including five species. The ideal-gas EOS coefficients match across backends and are runtime variables in a separate host translation unit.

## Build and verify

From the repository root, build the CPU executable with the production floating-point contraction setting and AVX2 instructions.

```sh
cmake -S tools/ppm4_benchmark -B build-ppm4-bench -DCMAKE_BUILD_TYPE=Release
cmake --build build-ppm4-bench -j2
build-ppm4-bench/ppm4_benchmark --backend cpu --batch 8 --verify-only
```

On Queen Bee, GCC 13.2 miscompiles the original CPU reference at `-O3`. Release builds with GCC 13.2 use `-O2` for the benchmark's `cpu.cpp`, including when it supplies the reference for CUDA verification. The CUDA device kernel uses its usual Release optimization.

To compare the three host designs with the same Kokkos SIMD-math library as production hydro, supply the HPX include directory and the Kokkos SIMD source directory from the Octo-Tiger build. The executable reports the active register widths. Variant 0 supplies the original CPU reference, and variants 1 through 3 use Kokkos SIMD.

```sh
cmake -S tools/ppm4_benchmark -B build-ppm4-kokkos -DCMAKE_BUILD_TYPE=Release \
  -DPPM4_BENCH_KOKKOS=ON -DPPM4_HPX_INCLUDE_DIR=/path/to/hpx/include \
  -DPPM4_KOKKOS_SIMD_INCLUDE_DIR=/path/to/octotiger-build/_deps/kokkossimd-src
cmake --build build-ppm4-kokkos -j2
build-ppm4-kokkos/ppm4_benchmark --backend cpu --batch 8 --samples 16 --repeats 3 --warmup 3
```

For a CUDA build, add `-DPPM4_BENCH_CUDA=ON` and set `CMAKE_CUDA_ARCHITECTURES` to the device's compute capability. For example, a Quadro P400 uses `-DCMAKE_CUDA_ARCHITECTURES=61`. Set `CMAKE_CUDA_HOST_COMPILER` if the installed CUDA toolchain requires a particular host compiler. Each backend validates every physical face and field, peak wave speed, peak face dimension and position, and both peak reconstructed states against CPU variant 0. The maximum allowed scaled error is 3 × 10⁻¹².

## Measure

```sh
build-ppm4-bench/ppm4_benchmark --backend cpu --batch 8 --samples 12 --warmup 2 --repeats 3
build-ppm4-cuda-bench/ppm4_benchmark --backend cuda --batch 1 --samples 12 --warmup 2 --repeats 3
build-ppm4-cuda-bench/ppm4_benchmark --backend cuda --batch 8 --samples 12 --warmup 2 --repeats 3
```

Variant 0 runs the original kernel on each backend. Variants 1, 2 and 3 call the corresponding candidate entry points. Runs warm each variant and rotate the first candidate every sample. Counts divisible by four give equal coverage of all four positions. A sample updates `2 × batch × repeats × 512` cells. The CPU steady-clock interval includes the kernel's internal scratch allocation and CFL-record lifetime. CUDA event intervals use one stream and a preallocated scratch pool shared by all variants. The `resident` interval keeps the packed inputs and outputs on device. The `pinned_copies` interval adds one H2D input and one D2H packed flux and CFL transfer per batch, matching production. Verification also inspects the separate device validity flags outside the timing intervals. Host packing, setup and input generation occur before timing.

For this block shape the CPU numerical scratch allocations are 389,936 bytes for variant 0, 452,440 for variant 1, 194,520 for variant 2 and 234,072 for variant 3. These figures exclude input fields, output fields and the returned CFL record.

The CSV output contains per-variant validation records, raw sample times, the 25th and 75th percentiles, median time and median throughput. The CUDA run also prints scratch bytes per block. For hardware counters, select one candidate with `--variant N`. After a passing verification, `--time-only` skips the reference evaluation. Whole-process counters still include setup and warm-up work. Record the compiler versions, build flags, CPU affinity, GPU model and clocks alongside results.

The measured kernel choices, throughput, scratch requirements and test results are recorded in the [MrCharlie benchmark report](mrcharlie.md).

## Production timesteps

Run the production Octo-Tiger build on a single allocated node. The CPU run requires Kokkos with SIMD enabled. To reproduce the concurrent CPU baseline, build Kokkos with HPX enabled and configure Octo-Tiger with `-DOCTOTIGER_WITH_HYDRO_HOST_HPX_EXECUTOR=ON`, `-DOCTOTIGER_WITH_MONOPOLE_HOST_HPX_EXECUTOR=ON` and `-DOCTOTIGER_WITH_MULTIPOLE_HOST_HPX_EXECUTOR=ON`. Use one task per kernel and `-DOCTOTIGER_PPM4_CPU_KERNEL=cached` as in the measured configuration. The CUDA run requires native hydro, FMM and fourth-order multigrid CUDA support. To use a separately optimized H&M build, pass its path with `--hm-executable`.

```sh
python3 tools/ppm4_benchmark/full_solver.py /path/to/octotiger --backend cpu --output cpu-results
python3 tools/ppm4_benchmark/full_solver.py /path/to/octotiger --backend cuda --output cuda-results
```

Pass `--hydro-only` to time the same production integrators with gravity disabled. For example, the following commands run four trials per method and backend.

```sh
python3 tools/ppm4_benchmark/full_solver.py /path/to/octotiger --hydro-only --backend cpu --trials 4 --output cpu-hydro
python3 tools/ppm4_benchmark/full_solver.py /path/to/octotiger --hydro-only --backend cuda --trials 4 --output cuda-hydro
```

In this mode each timed step includes reconstruction, fluxes, state updates, hydro halo exchanges and stage synchronization. Each run checks zero FMM work and zero gravitational potential. The analytic density wave is the exact force-free solution, so the final field deviations measure numerical error. The amortized stage time is the measured step time divided by the number of Runge–Kutta stages.

The default workload evolves a 32³ self-gravitating domain on 64 uniform leaves. The initial density is a diagonal sinusoid of amplitude 0.2 on a background of one, with pressure one and initial velocity (0.35, 0.35, 0.35). Both methods use the same analytic cell-average hydro boundary values of the force-free translating wave. The 12 evolved fields include five species, with all mass initially in the first. Each trial advances eight steps of 0.001 using eight HPX workers. Three independently started trials alternate the launch order. The CUDA configuration uses one GPU, one executor, a maximum of eight hydro blocks per launch and GPU root handling for both methods.

To compare the ten-stage SSPRK(10,4) with classical RK4 and legacy SSPRK3, add
`--methods legacy hanawa_mullen ssprk104` to a hydro-only run. The benchmark
rotates their launch order across trials. In Octo-Tiger itself, select
`--hydro_reconstruction=ppm4_ssprk104`. The `ppm4` setting selects classical RK4.
[Ten-stage timings and convergence](ssprk104.md)

Use `--end-time` and `--cfl` to compare methods over a common physical interval with adaptive timesteps. For SSPRK(10,4), the full-step Courant number is six times the base `--cfl`. This command targets a full-step Courant number of one.

```sh
python3 tools/ppm4_benchmark/full_solver.py /path/to/octotiger --backend cpu --hydro-only \
  --methods ssprk104 --cfl 0.16666666666666667 --end-time 2 --trials 4 --output cpu-courant-one
```

Root wall-clock timings bracket each batch of steps submitted to the application. In fixed-step mode the default is two warmup steps and six measured steps. In adaptive mode all steps count by default. With an explicit warmup, its last step must be a batch boundary. The advance timer includes hydro, halo exchanges, stage synchronization and, with gravity enabled, gravity and the initial multigrid solve of each batch. The process timer also includes startup, outer-loop regrids, diagnostics and output. Compare `median_advance_s` across methods for a common physical interval. The amortized stage time divides the step cost by the number of stages. Legacy SSPRK3 uses three, classical RK4 uses four, and SSPRK(10,4) uses ten.

The runner checks every timestep, final time, leaf count, finite CFL speeds, finite field deviations, and material density consistency. The final field values in `metrics.json` are volume-averaged absolute deviations from the force-free analytic wave. In this self-gravitating run they measure the evolved physical signal. The production H&M solver requires a residual at most 10⁻¹⁰ times the source norm for each solve. Legacy FMM uses opening angle 0.5. HPX counters verify the hydro backend, number of block-stage updates and the FMM compute backend. GPU counters give the achieved mean blocks per hydro launch.

`summary.csv` contains the min, median and max trial time per advanced step. Each process has a directory with its complete log, arguments and physical metrics. `run.json` identifies the executable and Octo-Tiger libraries by SHA-256 and records build options if the cache is present. Pass `--trials 1` for a pilot or `--levels 2 3` to compare 32³ and 64³.

The matched Queen Bee A100 and MrCharlie Kokkos SIMD runs used four trials per candidate. The report includes the actual launch sizes, full-step times, hydro-only rates and raw samples. [Queen Bee and Kokkos SIMD results](queenbee-and-kokkos.md)

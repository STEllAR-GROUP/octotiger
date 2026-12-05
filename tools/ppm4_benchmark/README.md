# PPM4 block benchmark

This benchmark calls the production CPU and CUDA block kernels on the same deterministic inputs. Each pass processes one batch of smooth rotating blocks and one batch with a rotating inclined discontinuity. Every block has 8³ active cells, three ghost layers and 15 conserved fields, including five species. The ideal-gas EOS coefficients match across backends and are runtime variables in a separate host translation unit.

## Build and verify

From the repository root, build the CPU executable with the production floating-point contraction setting and AVX2 instructions.

```sh
cmake -S tools/ppm4_benchmark -B build-ppm4-bench -DCMAKE_BUILD_TYPE=Release
cmake --build build-ppm4-bench -j2
build-ppm4-bench/ppm4_benchmark --backend cpu --batch 8 --verify-only
```

For a CUDA build, add `-DPPM4_BENCH_CUDA=ON` and set `CMAKE_CUDA_ARCHITECTURES` to the device's compute capability. For example, a Quadro P400 uses `-DCMAKE_CUDA_ARCHITECTURES=61`. Set `CMAKE_CUDA_HOST_COMPILER` if the installed CUDA toolchain requires a particular host compiler. Each backend validates every physical face and field, peak wave speed, peak face dimension and position, and both peak reconstructed states against CPU variant 0. The maximum allowed scaled error is 3 × 10⁻¹².

## Measure

```sh
build-ppm4-bench/ppm4_benchmark --backend cpu --batch 8 --samples 12 --warmup 2 --repeats 3
build-ppm4-cuda-bench/ppm4_benchmark --backend cuda --batch 1 --samples 12 --warmup 2 --repeats 3
build-ppm4-cuda-bench/ppm4_benchmark --backend cuda --batch 8 --samples 12 --warmup 2 --repeats 3
```

Variant 0 runs the original kernel on each backend. Variants 1, 2 and 3 call the corresponding candidate entry points. Runs warm each variant and rotate the first candidate every sample. Counts divisible by four give equal coverage of all four positions. A sample updates `2 × batch × repeats × 512` cells. The CPU steady-clock interval includes the kernel's internal scratch allocation and CFL-record lifetime. CUDA event intervals use one stream and a preallocated scratch pool shared by all variants. The `resident` interval keeps the packed inputs and outputs on device. The `pinned_copies` interval adds one H2D input and one D2H packed flux and CFL transfer per batch, matching production. Verification also inspects the separate device validity flags outside the timing intervals. Host packing, setup and input generation occur before timing.

For this block shape the CPU numerical scratch allocations are 480,128 bytes for variant 0, 557,056 for variant 1, 239,616 for variant 2 and 273,120 for variant 3. These figures exclude input fields, output fields and the returned CFL record.

The CSV output contains per-variant validation records, raw sample times, the 25th and 75th percentiles, median time and median throughput. The CUDA run also prints scratch bytes per block. For hardware counters, select one candidate with `--variant N`. After a passing verification, `--time-only` skips the reference evaluation. Whole-process counters still include setup and warm-up work. Record the compiler versions, build flags, CPU affinity, GPU model and clocks alongside results.

The measured kernel choices, throughput, scratch requirements and test results are recorded in the [MrCharlie benchmark report](mrcharlie.md).

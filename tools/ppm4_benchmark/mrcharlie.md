# Hanawa–Mullen hydro on MrCharlie

The PPM4 flux benchmark processes one Runge–Kutta stage of face reconstruction, both HLLC solves, transverse face integration and CFL selection. The workload mixes smooth rotating gas with an inclined rotating material discontinuity. Each leaf has 8³ physical cells, three ghost layers and 15 fields, including five species.

## SIMD

Median throughput is in thousands of cell updates per second on one Xeon Gold 5118 core. Scratch is the numerical workspace per active leaf. Input, destination flux and the returned CFL record are additional.

| CPU kernel | Faces per HLLC group | Batch 1 | Batch 8 | Batch 8 speedup | Scratch bytes | Retired instructions/cell |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 4 | 189.0 | 185.1 | 1.000× | 480,128 | 40,238 |
| cached | 4 | 254.8 | 250.2 | 1.352× | 557,056 | 27,700 |
| streaming | 4 | 208.1 | 204.1 | 1.103× | 239,616 | 34,951 |
| paired | 2 × 4 | 241.4 | 236.6 | 1.278× | 273,120 | 28,616 |

The cached kernel reuses corrected cell primitives in three sweeps and had the highest throughput. Streaming stores six raw primitive planes and used the least scratch. The paired kernel keeps only inverse density, pressure and the energy-recovery residual in its raw cache. It reconstructs the other fields from conserved values as it computes the Laplacian. Its HLLC arithmetic processes eight faces as two explicit four-double SIMD packs. The AVX2 build emitted paired YMM arithmetic, including packed divide and square root.

The production default is `paired`. It used 43.1% less scratch and retired 28.9% fewer user instructions per updated cell than the original. The four-face cached kernel was faster by 5.7% at batch eight and used more than twice the scratch of the paired kernel.

## Native CUDA

Median throughput is in thousands of cell updates per second on the Quadro P400. Resident timings retain input and output on device. Transfer timings include one pinned H2D input and one pinned D2H flux/CFL result per batch. Each leaf transfers 329,632 bytes to the device and 207,640 bytes back.

| CUDA kernel | Compute launches per batch | Resident, batch 1 | With copies, batch 1 | Resident, batch 8 | With copies, batch 8 | Batch 8 speedup with copies | Global scratch bytes/leaf |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 12 | 236.1 | 229.4 | 307.9 | 295.8 | 1.000× | 966,216 |
| directions | 5 | 293.9 | 283.9 | 328.4 | 314.6 | 1.063× | 1,394,184 |
| tiled | 4 | 211.2 | 206.3 | 228.9 | 222.3 | 0.752× | 726,016 |
| specialized | 12 | 292.6 | 282.1 | 348.6 | 333.0 | 1.126× | 966,216 |

The directions kernel processes all three orientations together. The tiled kernel keeps both Riemann solves and transverse face integration within a shared-memory tile. It requires 24.9% less global scratch than the original and had the lowest throughput on the P400. At 15 fields its fused kernel used 137 registers per thread and 39,136 bytes of shared memory per thread block. The specialized kernel fixes the configured leaf width and common field counts at compile time. Its final face kernel used 126 registers per thread, down from 178 in the original. Other field counts and leaf widths have a general path.

The SM61 production default is `specialized`. It led at batch eight with the original scratch size and was within 0.7% of the fastest transfer-inclusive kernel at batch one. The directions kernel uses 44.3% more scratch.

## Measurement and verification

The host compiler was GCC 13.3.0 with `-O3 -DNDEBUG -march=x86-64-v3 -ffp-contract=off` for every CPU variant, including the original. The GPU build used CUDA 12.0.140, SM 6.1 and `--fmad=false` with NVIDIA driver 580.178.04. The benchmark ran under the shared machine and GPU locks with the submitting thread pinned to logical CPU 3. CPU timings use one thread. Blocks within a CPU batch run in sequence.

Each case used three warm-up rounds, 16 measured rounds with rotating kernel order, and three repetitions per round. Each repetition processes one smooth batch and one discontinuous batch. Each batch-eight sample therefore represents 24,576 cell updates. Raw samples include elapsed seconds and throughput. Each retired-instruction count came from a separate whole-process Linux `perf stat` run with `--backend cpu --batch 8 --samples 8 --warmup 1 --repeats 8 --variant N --time-only`, covering 589,824 updates including warm-up. The counts also include input preparation and reporting. HPX scheduling, host packing, gravity and whole-step application time fall outside these kernel measurements.

Every variant was checked against the existing CPU kernel for all face fluxes, the maximum wave speed, its face and both reconstructed states. At batch eight this compares 415,280 doubles per variant. The largest scaled absolute difference was 8.7 × 10⁻¹⁹ on the benchmark inputs. On a separate mixed Fourier MMS with exact cell-average Euler flux divergence, the minimum observed order across density, three momenta and energy was 4.017 from 64³ to 128³. Adjacent and periodic copies of the tested x-normal faces agreed exactly. Odd block widths and the white-dwarf and gas-plus-radiation equations of state were also checked. CPU sanitizer checks and device allocation guard checks passed. The installed CUDA Compute Sanitizer exited before instrumentation.

The production paired kernel also evolved the RK4 entropy-wave MMS. Its density L1 errors at 16³, 32³ and 64³ were 2.5560410 × 10⁻⁵, 1.6447240 × 10⁻⁶ and 1.0334970 × 10⁻⁷, giving orders of 3.958 and 3.992. With Hanawa–Mullen gravity enabled on eight leaves, the specialized CUDA kernel reproduced the previous CUDA run exactly over 57,344 one-species output values. With five species, the largest absolute difference between the paired CPU and specialized GPU runs over 73,728 final hydro and gravity values was 2.22 × 10⁻¹⁶.

To select a kernel at configure time, set `OCTOTIGER_PPM4_CPU_KERNEL` or `OCTOTIGER_PPM4_CUDA_KERNEL` to a kernel name from the corresponding table. In the standalone benchmark, the row order of each table corresponds to `--variant 0` through `--variant 3`. The recorded runs used `--samples 16 --warmup 3 --repeats 3` with batch sizes 1 and 8. [Build and run instructions](README.md) · [Raw timing samples](mrcharlie-samples.csv)

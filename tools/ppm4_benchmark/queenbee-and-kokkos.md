# Hanawa–Mullen versus legacy PPM+FMM on MrCharlie and Queen Bee

With concurrent Kokkos SIMD on eight MrCharlie cores, legacy PPM+FMM took 0.273 s per step on a 32³ mesh. The same solver took 0.0640 s using native CUDA on Queen Bee’s A100, a 4.27× speedup. The original 42.2× cross-machine ratio used a serialized Kokkos CPU configuration. For the complete H&M hydro and gravity solver, the eight-core time was 2.289 s and the A100 time was 1.805 s.

| Backend and H&M hydro kernel | Legacy PPM+FMM, seconds/step | H&M hydro+Poisson, seconds/step | H&M time / legacy time |
|---|---:|---:|---:|
| MrCharlie, Kokkos SIMD with HPX executors, cached primitives | **0.2734** [0.2701–0.2772] | 2.2887 [2.2531–2.3426] | 8.37× |
| MrCharlie, Kokkos SIMD with shared Serial executor, cached primitives | 2.7001 [2.6872–2.7229] | **2.2900** [2.2507–2.3318] | 0.848× |
| Queen Bee A100, native CUDA, shared tile | 0.06400 [0.06311–0.06496] | **1.80498** [1.74104–1.83342] | 28.20× |
| Queen Bee A100, native CUDA, parallel directions | 0.06326 [0.06303–0.06396] | 1.83340 [1.80991–1.87025] | 28.98× |

Values are medians with the minimum and maximum in brackets, from four trials per solver in each row. The A100 finalists ran within a single allocation on qbd496, in the order parallel directions, tiled, tiled, parallel directions. Each group ran two trials of each solver in alternating order. The median of the actual mean H&M launch sizes was 4.78 leaves for tiled and 4.79 for parallel directions, with a maximum batch size of eight. The tiled median step time was 1.55% lower, although the trial ranges overlapped. It used 47.9% less global scratch per leaf. A production build targeting only SM80 now selects tiled with the default `OCTOTIGER_PPM4_CUDA_KERNEL=auto`. An explicit setting such as `directions` overrides it. [All 32 full-step trials](full-step-trials.csv)

## Hydro-only timesteps

With self-gravity off, H&M advanced a full timestep 1.61× faster than legacy PPM on eight MrCharlie cores. On a Queen Bee A100, H&M took 1.7% longer per full timestep. Each H&M step uses four RK stages and each legacy step uses three.

| Backend | Legacy ms/step | H&M ms/step | Legacy ms/stage | H&M ms/stage |
|---|---:|---:|---:|---:|
| MrCharlie, concurrent Kokkos SIMD | 185.90 | 115.21 | 61.97 | 28.80 |
| Queen Bee A100, native CUDA | 39.85 | 40.52 | 13.28 | 10.13 |

Entries are medians. Each method ran four times on MrCharlie, and eight times on qbd487 across Slurm jobs 1238479 and 1238481. One A100 H&M trial took 149.26 ms/step. The other seven were 40.19–40.97 ms/step. The table retains all trials. Both GPU allocations used the same A100. H&M used the cached host and tiled CUDA kernels. [All rerun trials](hydro-only-rerun.csv) · [Prior hydro-only trials](hydro-only-trials.csv)

The translating density wave used 32³ cells, 64 leaves and five species. Each process advanced eight steps of 0.001. The timer discarded the first two steps and included reconstruction, fluxes, halo exchange, cell updates and RK synchronization. The per-stage column divides the measured full-step time by the method’s stage count. Each process reported 1,536 legacy or 2,048 H&M hydro leaf updates, zero FMM evaluations and zero gravitational potential. At time 0.008 the mean absolute density error was 2.0583 × 10⁻⁴ for legacy and 1.6512 × 10⁻⁷ for H&M on both machines.

The coupled results after replacing the isolated multipole quadrature with the corrected row sweep are in the [full hydro and gravity comparison](boundary-rows.md).

## Why the original CPU baseline was slow

The original eight-worker run selected the Kokkos Serial backend for legacy hydro and both FMM kernels. In HPX-Kokkos 0.4.1, an independent Serial executor default-constructs the Kokkos execution space. In Kokkos 4.5.1 those objects use the same underlying instance, whose mutex covers the parallel loop. The measured legacy rate therefore included workers contending for the same execution space. With one, two, four and eight pinned workers, legacy took 1.269, 1.713, 2.592 and 2.705 s per step, respectively. These shorter diagnostic runs used four steps with the last two timed, two trials per worker count.

As a control, we changed only the execution space passed to the legacy hydro and FMM loop policies and repeated the original eight-step experiment. Using the shared instance took 2.687 s per step. Giving each worker its own Serial instance yielded 0.272 and 0.269 s in two runs. FMM and hydro block counts and all 15 printed field norms matched. The **HPX executor** row above uses Octo-Tiger’s supported build options and the production kernels, with four independent trials for each solver. [Reproduction settings](README.md)

H&M has a separate bottleneck. In an eight-worker CPU replay, 2.159 s of its 2.294 s step was inside the Poisson solves, including 1.778 s evaluating isolated physical boundaries. There were nine Poisson solves per two timed steps. The degree-eight multipole boundary evaluation runs on the host even when the high-order stencil runs on the GPU. The original A100 pilot also recorded a fixed-mesh regrid plus gravity solve with a median of 0.442 s for H&M versus 0.0124 s for legacy FMM over the last four passes. Those outer passes are outside the step timer. The archived A100 data do not resolve individual Poisson phases.

## What a step includes

The initial condition was the smooth three-dimensional `HYDRO_MMS` density wave with self-gravity enabled, 15 fields and 64 uniform 8³ leaves. Each process advanced eight fixed steps of 0.001, to a final time of 0.008. After the first two steps, the timer measured three consecutive two-step advances. It brackets the driver's completed `step(nsteps)` call, including hydro, gravity, stage communication and synchronization. It excludes process startup, regridding outside that call, diagnostics and output. Each solver used one HPX locality and eight workers pinned to distinct physical cores.

Legacy used production PPM, SSPRK3 and FMM at θ = 0.5. H&M used PPM4, classical RK4, fourth-order isolated Poisson gravity and conservative hydro–gravity sources. Its multigrid solve enforced a relative residual tolerance of 10⁻¹⁰ at each gravity solve. On MrCharlie, both hydro paths and the H&M Poisson and legacy FMM stencil kernels used Kokkos SIMD. On Queen Bee, both hydro paths, legacy FMM and the H&M high-order Poisson stencil used native CUDA. H&M runs the composite multigrid correction on the host. A full-step ratio includes these different integration stages and gravity algorithms.

Across the eight advanced steps, the backend counters recorded 1,536 hydro leaf updates for legacy and 2,048 for H&M in every process. Each legacy run also recorded 3,720 particle–particle and 523 multipole FMM block evaluations. All 15 final field diagnostics agreed to the reported precision between CPU and GPU for each method. These diagnostics measure departure from the force-free translating wave as self-gravity acts. The two solvers advanced the same physical time at the same resolution. The timing measures the complete step and gives no breakdown of the A100 time by hydro, gravity or synchronization. [Configuration and reproduction](README.md)

## CUDA hydro on an A100

Median throughput in millions of physical cell updates per second, including one pinned host-to-device input and one device-to-host flux and CFL result per batch. The original and size-specialized kernels launch 12 compute kernels per batch. Parallel directions launches five and the shared tile launches four.

| Blocks per launch | Original | Parallel directions | Shared tile | Size-specialized |
|---:|---:|---:|---:|---:|
| 1 | 1.318 | **3.064** | 3.038 | 1.446 |
| 2 | 2.458 | **5.320** | 5.276 | 2.670 |
| 3 | 3.501 | **7.210** | 7.148 | 3.789 |
| 4 | 4.395 | **8.622** | 8.423 | 4.725 |
| 5 | 5.215 | **9.335** | 8.959 | 5.577 |
| 6 | 5.982 | **9.776** | 9.620 | 6.387 |
| 7 | 6.656 | **10.172** | 10.029 | 7.069 |
| 8 | 7.203 | 10.669 | **10.740** | 7.690 |
| 32 | 11.642 | **14.072** | 13.267 | 12.472 |
| 64 | 13.384 | **15.010** | 13.865 | 14.160 |

The production comparison allows the HPX hydro launcher to group up to eight leaves at a time. At five blocks per launch, parallel directions delivered 9.335 million cells/s and tiled delivered 8.959 million with transfers. At eight, tiled delivered 10.740 million cells/s and used 726,016 bytes of global scratch per leaf, versus 1,394,184 bytes for parallel directions. The original and size-specialized kernels used 966,216 bytes. All four transfer 329,632 bytes of input and 207,640 bytes of output per leaf.

With data already resident on the A100, the eight-block rates were 10.735, 20.740, 21.155 and 11.852 million cells/s in table order. Each sample included one smooth rotating batch and one batch with a rotating inclined material discontinuity, repeated three times. The program warmed up each schedule three times, then measured 16 samples in rotating order with CUDA events. The 64-block verification compared 3,322,240 face flux and CFL values per variant against the CPU reference. The maximum scaled difference was 2.78 × 10⁻¹⁷.

Slurm job 1236357 ran batch sizes 1, 8, 32 and 64 on qbd497. Job 1236375 ran sizes 2 through 7 on qbd496. Both used one A100 80 GB PCIe, driver 590.48.01, CUDA 12.9.41 and a native SM80 image built at `-O3 --fmad=false`. The original host reference compiled with GCC 13.2.0 at `-O3` crashed during verification in its nested sweep. Rebuilding the host reference at `-O2` passed numerical checks using the same SM80 device object. [Raw CUDA samples](queenbee-samples.csv)

## SIMD hydro on MrCharlie

| H&M hydro kernel | Batch 1, thousands of cells/s | Batch 8, thousands of cells/s | Scratch bytes per leaf |
|---|---:|---:|---:|
| Original H&M, std SIMD | 217.4 | 210.5 | 480,128 |
| Cached primitives, four faces | 324.3 | 320.1 | 557,056 |
| Six streaming planes, four faces | 283.6 | 278.9 | 239,616 |
| Compact cache, two four-double registers | 303.2 | 300.4 | 273,120 |

These medians use one Xeon Gold 5118 core, GCC 13.3.0, AVX2 and 16 alternating samples. The full application used the fastest candidate, `cached`. Its limiter and HLLC solver use the same Kokkos SIMD-math library as the legacy CPU path. The eight-face option keeps two explicit 256-bit packs live through one HLLC solve. The production Kokkos cached solver achieved order 4.017 on the 64³ to 128³ mixed Euler MMS. [Raw Kokkos samples](kokkos-samples.csv)

The table includes the existing std SIMD H&M backend for comparison. At batch eight, the cached Kokkos kernel delivered 1.52× its throughput. The paired kernel used 51.0% less scratch than cached and delivered 93.8% of its throughput. The paired kernel remains the production host default. Select `-DOCTOTIGER_PPM4_CPU_KERNEL=cached` for the CPU configuration used in the full-step comparison. [Kernel implementation and prior AVX2 measurements](mrcharlie.md)

# Pan DG, PPM4, and legacy PPM on an oblique entropy wave

All three solvers evolve the same unforced three-dimensional ideal-gas Euler solution on `[-1,1]³` through `t = 0.02`. Pressure is one, each Cartesian velocity component is 0.35, and γ is 5/3. Density is `1 + 0.2 sin(π (x + y + z − 1.05 t))`. The physical boundaries use analytic wave data. Pan DG evaluates exterior face traces at stage times, PPM4 fills ghost-cell averages at stage times, and production legacy PPM fills them at the beginning-of-step time throughout its stages. The Cartesian grids have 8, 16, and 32 cells per axis with 2, 4, and 8 fixed timesteps, respectively. Self-gravity and DG oscillation elimination are off for this smooth-wave test.

The common error is the mean absolute difference between numerical and exact density **cell averages**. The exact average multiplies the sine amplitude by `sinc(π Δx / 2)³`, where `sinc(u) = sin(u) / u`. The DG polynomial error uses four Gauss points per direction in each cell to integrate the absolute density error. Refinement orders use `log₂(error_coarse / error_fine)`.

## Convergence

| Density L1 | 8³ | 16³ | 32³ | Order 8→16 | Order 16→32 |
|---|---:|---:|---:|---:|---:|
| Pan DG cell averages | 1.11706e−6 | 7.22214e−8 | 3.26110e−9 | 3.95 | 4.47 |
| PPM4 cell averages | 8.45634e−4 | 6.68323e−6 | 4.12006e−7 | 6.98 | 4.02 |
| Legacy PPM cell averages | 5.57902e−3 | 2.56062e−3 | 4.29214e−4 | 1.12 | 2.58 |
| Pan DG polynomial | 2.31038e−4 | 1.56119e−5 | 1.06455e−6 | 3.89 | 3.87 |

At 32³, Pan DG's density cell-average error was 126 times smaller than PPM4's on this constant-pressure wave. The scheme stores 20 coefficients per Euler field, and its full density polynomial converged at an observed order of 3.87 over the final refinement.

The SIMD/CUDA parity test compares every modal coefficient after evolution with periodic boundaries, exact wave boundaries, and active shock limiting. The maximum absolute difference was `1.33e−15` and NVIDIA Compute Sanitizer reported zero errors. A separate periodic 9³ Sod run at γ = 1.4 placed the initial jump inside a cell. After six steps to `t = 0.05`, both backends gave minimum cell-average density 0.12442923 and pressure 0.09936764, with total mass within `3e−15` of 4.5.

## Timing scope

The benchmark measures the wall time to advance eight timesteps at 32³. Each sample starts a fresh process. Initialization, final diagnostics and shutdown are outside the advance timer. The CSV also contains complete process times. Pan DG stores 20 coefficients per Euler field per cell and uses SSPRK3. Its CUDA stages run on resident device arrays and the advance timer includes their final synchronization. Octo-Tiger uses 8³-cell leaf blocks and advances eight fields, including one species, dual energy and potential. Its timer includes HPX task scheduling, halo exchange and the RK updates. The CUDA runs include the production per-block device transfers. PPM4 uses classical RK4 and legacy PPM uses three stages. The script checks the exact number of measured leaf-stage calls for each PPM backend.

| Scheme | SIMD advance, s | CUDA advance, s | SIMD whole process, s | CUDA whole process, s |
|---|---:|---:|---:|---:|
| Pan DG | 3.280 | 11.418 | 3.437 | 11.801 |
| PPM4 | 1.115 | 2.025 | 2.018 | 3.037 |
| Legacy PPM | 1.359 | 3.207 | 2.241 | 4.236 |

Times are medians of three runs, with the method order reversed on the second run. PPM4 advanced the 32³ mesh fastest on both backends. Pan DG reached a cell-average error below `1e−6` at 16³ in 0.162 s on SIMD and 0.721 s on CUDA (one sample each). PPM4 first crossed that threshold at 32³. [Raw measurements for all grids and repetitions](pan_hydro_mrcharlie.csv)

## Reproduction

Both Release builds provide the `unitiger` and `octotiger` executables. On MrCharlie the CPU build used GNU C++ 13.3 with `-O3 -march=x86-64-v3` (four double lanes) and OpenMP. The Octo-Tiger build enabled `OCTOTIGER_WITH_HYDRO_HOST_HPX_EXECUTOR=ON` for parallel legacy hydro execution and used the `cached` Kokkos SIMD PPM4 host variant. The native CUDA build used toolkit 12.0 and `sm_61` with the `auto` PPM4 kernel. Both builds disabled floating-point contraction. Four distinct physical cores of one Intel Xeon Gold 5118 socket were used with a single 2 GiB Quadro P400.

```sh
OMP_PROC_BIND=true OMP_PLACES=cores taskset -c 4-7 \
  python3 test_problems/pan_hydro_comparison.py \
    --unitiger "$KOKKOS_BUILD/unitiger" --unitiger-cuda "$CUDA_BUILD/unitiger" \
    --octotiger-simd "$KOKKOS_BUILD/octotiger" \
    --octotiger-cuda "$CUDA_BUILD/octotiger" \
    --min-dg-order 3.5 --output pan_hydro_mrcharlie.csv
```

## Periodic self-gravity

Uni-Tiger also implements the well-balanced Euler–Poisson update from
[Pan et al., §3.4](https://doi.org/10.1016/j.jcp.2026.114807) on the same uniform P3 mesh.
For a hydrostatic polytrope or a Jeans perturbation on the periodic cube, run:

```sh
unitiger --hydro=pan_dg --problem=polytrope --backend=simd --cells=8
unitiger --hydro=pan_dg --problem=jeans --backend=cuda --cells=8 --four-pi-G=60
```

Both backends accept either problem. The Poisson solve subtracts the mean
density and fixes the mean potential to zero. The conserved energy density
is gas energy plus half the product of the density perturbation from the mean
and the potential. The driver prints its integral as `total_energy`.
The implementation uses periodic wraparound with alternating LDG face traces
and matrix-free preconditioned conjugate gradients. The gravity runs use SSPRK3
on smooth positive states with oscillation elimination off.

The `pan_dg_self_gravity` tests check every coefficient of a stationary oblique
polytrope, then evolve a growing Jeans mode and measure the exchange between gas
and binding energy. They recompute the potential from the returned gas state
to check the conserved energy independently of the integrator.

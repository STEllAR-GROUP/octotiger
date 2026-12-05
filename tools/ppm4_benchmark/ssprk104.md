# Ten-stage SSPRK(10,4) with PPM4 hydro

Select `--hydro_reconstruction=ppm4_ssprk104` for Ketcheson’s ten-stage, fourth-order SSP integrator, or `--hydro_reconstruction=ppm4` for classical four-stage RK4. Both use the same PPM4 reconstruction and flux solver. The ten-stage update reuses the current and saved fluid states, including outflows. It uses zero additional RK storage beyond those two states. Sources and physical ghost cells use the time of each intermediate solution, including the return to one-third of a timestep after the fifth evaluation. [Ketcheson’s SSPRK(10,4) tableau](https://ketch.github.io/numipedia/methods/SSPRK%2810%2C4%29.html)

Hanawa and Mullen describe a low-storage, strong-stability-preserving fourth-order RK method and cite Ketcheson (2010). They give no stage count or coefficients for it. Their Jeans-wave test also includes RK3 runs. [Hanawa and Mullen, §IV](https://arxiv.org/html/2502.18794v1#S4)

## Same timestep

Median wall time per complete hydro step on the gravity-off 32³ translating density wave, with 64 eight-cell-wide leaves, five species and 15 fields. Each method ran four trials of eight steps at Δt = 0.001. The timer discarded two warmup steps and measured the next six. It includes fluxes, halo exchange, cell updates and synchronization. Each process recorded zero FMM evaluations and zero gravitational potential.

| Method | Stages | MrCharlie, ms/step | Queen Bee, ms/step | Density L1 at t = 0.008 |
|---|---:|---:|---:|---:|
| Legacy PPM, SSPRK3 | 3 | 187.50 | 40.17 | 2.058304 × 10⁻⁴ |
| PPM4, classical RK4 | 4 | 115.84 | 40.45 | 1.651167 × 10⁻⁷ |
| PPM4, SSPRK(10,4) | 10 | 274.98 | 94.67 | 1.651167 × 10⁻⁷ |

Each ten-stage run counted 5,120 hydro block updates, compared with 2,048 for classical RK4. The ten-stage full step took 2.37× the classical RK4 time on MrCharlie and 2.34× on Queen Bee. MrCharlie used eight physical cores with concurrent Kokkos SIMD and the cached PPM4 kernel. Queen Bee used the tiled native SM80 kernel, one A100 80 GB PCIe on qbd487 and eight pinned CPU workers.

## Larger timesteps

Each trial started at t = 0 and ended at t = 0.24. The wall times cover t = 0.08 through t = 0.24. Each entry is the median of two trials. Density L1 is the mean absolute error against the analytic cell averages at the final time. [All CPU and GPU trials, counters and errors](ssprk104-trials.csv)

| Method | Δt | Timed steps | Timed RHS evaluations per cell | MrCharlie, s | Queen Bee, s | Density L1 at t = 0.24 |
|---|---:|---:|---:|---:|---:|---:|
| Classical RK4 | 0.008 | 20 | 80 | 2.308 | 0.866 | 4.863801 × 10⁻⁶ |
| SSPRK(10,4) | 0.020 | 8 | 80 | 2.202 | 0.753 | 4.864654 × 10⁻⁶ |
| Classical RK4 | 0.020 | 8 | 32 | 0.936 | 0.323 | 4.885937 × 10⁻⁶ |

Both methods completed the larger step. At Δt = 0.020, ten stages reduced density error by 0.44% and took 2.35× the CPU time and 2.33× the A100 time of classical RK4. These measurements cover the listed timesteps on this smooth wave. The equal-work runs alternated classical, ten-stage, ten-stage, classical. Queen Bee used Slurm job 1238518 for the matched and equal-work runs and job 1238523 for the classical larger-step control.

## Accuracy checks

The nonlinear, explicitly time-dependent ODE regression measured fourth-order temporal convergence, with order 3.996 on its finest timestep pair. The production Kokkos PPM4 hydro run at t = 0.08 gave density L1 errors of 2.549356 × 10⁻⁵, 1.646812 × 10⁻⁶ and 1.033487 × 10⁻⁷ on 16³, 32³ and 64³ cells. The observed orders were 3.952 and 3.994. [Stage regression](../../test_problems/ssprk104.cpp) · [Hydro convergence test](../../test_problems/ppm4_convergence.py)

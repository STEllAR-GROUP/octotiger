# Ten-stage SSPRK(10,4) with PPM4 hydro

Select `--hydro_reconstruction=ppm4_ssprk104` for Ketcheson’s ten-stage, fourth-order SSP integrator, or `--hydro_reconstruction=ppm4` for classical four-stage RK4. Both use the same PPM4 reconstruction and flux solver. The ten-stage update reuses the current and saved fluid states, including outflows. It uses zero additional RK storage beyond those two states. Sources and physical ghost cells use the time of each intermediate solution, including the return to one-third of a timestep after the fifth evaluation. [Ketcheson’s SSPRK(10,4) tableau](https://ketch.github.io/numipedia/methods/SSPRK%2810%2C4%29.html)

Hanawa and Mullen describe a low-storage, strong-stability-preserving fourth-order RK method and cite Ketcheson (2010). They give no stage count or coefficients for it. Their Jeans-wave test also includes RK3 runs. [Hanawa and Mullen, §IV](https://arxiv.org/html/2502.18794v1#S4)

## Adaptive hydro timesteps

Octo-Tiger sets the ten-stage hydro timestep to `6 * cfl * dx / a_max` using the limiting leaf's maximum directional face wave speed. Each forward-Euler substep uses one sixth of that timestep. With `--cfl=0.16666666666666667` the full step has Courant number one. An explicit `--hard_dt` or the remaining time to the endpoint can shorten a step. The SSP coefficient multiplies a forward-Euler timestep that satisfies the stability condition for the spatial operator. [Ketcheson, 2008](https://doi.org/10.1137/07070485X)

The 32³ gravity-off oblique density wave ran from zero to `t=2` with adaptive steps. The table gives median wall time spent advancing the solution across four trials. Each run used 64 leaves and eight pinned HPX workers. MrCharlie used concurrent Kokkos SIMD and the cached PPM4 kernel. Queen Bee used one A100 80 GB PCIe on qbd487 and the tiled SM80 PPM4 kernel. The CPU and GPU returned the same density errors to the seven digits printed by the solver. [Individual trials, process times and work counts](ssprk104-cfl-trials.csv)

| Hydro method | Base CFL | Peak full-step Courant | Steps | RHS evaluations per cell | MrCharlie, s | Queen Bee, s | Density L1 at t = 2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| PPM4, SSPRK(10,4) | 1/6 | 1.0 | 58 | 580 | 15.975 | 5.384 | 2.840884 × 10⁻⁵ |
| PPM4, SSPRK(10,4) | 0.3 | 1.8 | 32 | 320 | 8.854 | 2.985 | 2.879561 × 10⁻⁵ |
| PPM4, classical RK4 | 0.3 | 0.3 | 196 | 784 | 22.549 | 7.857 | 2.835997 × 10⁻⁵ |
| Legacy PPM, SSPRK3 | 0.3 | 0.3 | 196 | 588 | 36.955 | 7.866 | 1.767769 × 10⁻² |

With the ten-stage method at base 1/6, the first timestep was 0.03485071 and the peak Courant number computed from the printed timestep and wave speed was 1.00000037 on both machines. At the same full Courant number, classical RK4 aborted during step 15 after its dual-energy variable `tau` became negative. Compared with the successful classical RK4 run at 0.3, the ten-stage method at full Courant one was 1.41× faster on MrCharlie and 1.46× faster on Queen Bee. Its density error was 0.17% larger. Including startup, outer regrids and diagnostics, the respective ten-stage process times were 17.235 s and 6.653 s.

A single trial per machine at the default base CFL 0.4 (full Courant 2.4) reached `t=2` in 24 ten-stage steps, with density L1 of 3.171864 × 10⁻⁵. At base CFL 1 (full Courant 6), the ten-stage solver advanced three steps to `t=0.6272292` on both machines and then encountered negative `tau` during step four. Legacy PPM at base 1 encountered negative density during step four. The larger successful Courant numbers apply to this smooth wave.

## Fixed timestep comparisons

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

At a full Courant number of one, the adaptive SSPRK(10,4) Kokkos SIMD runs at `t=0.24` gave density L1 errors of 7.616842 × 10⁻⁵, 4.869355 × 10⁻⁶ and 3.025105 × 10⁻⁷ for 16³, 32³ and 64³ cells. The observed orders were 3.967 and 4.009. Each resolution reached its requested end time and its peak reported Courant number was within 4 × 10⁻⁷ of one. The regression checks both the observed Courant number and the convergence rate.

The nonlinear, explicitly time-dependent ODE regression measured fourth-order temporal convergence, with order 3.996 on its finest timestep pair. The production Kokkos PPM4 hydro run at t = 0.08 gave density L1 errors of 2.549356 × 10⁻⁵, 1.646812 × 10⁻⁶ and 1.033487 × 10⁻⁷ on 16³, 32³ and 64³ cells. The observed orders were 3.952 and 3.994. [Stage regression](../../test_problems/ssprk104.cpp) · [Hydro convergence test](../../test_problems/ppm4_convergence.py)

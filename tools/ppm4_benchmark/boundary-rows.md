# Full timesteps with the corrected isolated boundary row sweep

| Backend | Previous H&M, s/step | H&M row sweep, s/step [range] | Legacy PPM+FMM rerun, s/step [range] | H&M speedup over previous | H&M / legacy time |
|---|---:|---:|---:|---:|---:|
| MrCharlie, concurrent Kokkos SIMD | 2.28874 | 0.70415 [0.69394–0.71513] | 0.26900 [0.26687–0.27101] | 3.25× | 2.62× |
| Queen Bee A100, native CUDA | 1.80498 | 0.37739 [0.36775–0.38754] | 0.06299 [0.06255–0.06347] | 4.78× | 5.99× |

The medians cover four alternating trials per method on the 32³ self-gravitating density wave, with 64 leaves, 15 fields and eight fixed timesteps of 0.001. Each trial measured three two-step advances after two warmup steps. Legacy used PPM, SSPRK3 and FMM with θ = 0.5. H&M used PPM4, classical RK4 and degree-8 isolated Poisson gravity with a relative residual tolerance of 10⁻¹⁰. Each method’s 15 final L1 diagnostics matched across machines and with its prior quadrature runs to printed precision. [Individual trials and counters](boundary-row-trials.csv) · [Previous coupled timings](queenbee-and-kokkos.md)

MrCharlie ran eight physical Xeon Gold 5118 cores with the cached H&M kernel, AVX2 Kokkos SIMD and all three HPX executor options enabled. Queen Bee job 1238471 ran on qbd487 with eight CPU workers, one A100 80 GB PCIe, native SM80 code, tiled H&M hydro and a maximum of eight leaves per launch. The H&M high-order stencil runs on the selected compute backend. The isolated boundary and composite multigrid correction run on the host. [Build options and timing driver](README.md)

## Time inside H&M gravity

One separate instrumented run per machine used the same step boundaries. The measured six steps included 24 RK gravity solves and three batch-initial solves. The boundary total includes the higher source moments and the row evaluation with all local copies. The gravity total includes the boundary and V-cycles.

| Mean ms per measured full step | MrCharlie | Queen Bee |
|---|---:|---:|
| Source moments, degrees 2–8 | 67.30 | 23.37 |
| Row evaluation and scatter | 9.77 | 3.96 |
| Complete isolated boundary | 77.08 | 27.33 |
| Multigrid V-cycles | 483.42 | 243.81 |
| Complete gravity solves | 577.06 | 290.15 |
| Complete advance | 708.39 | 366.83 |

The median production row fill per gravity solve was **1.253 ms on MrCharlie** and **0.822 ms on the Queen Bee host**. The earlier MrCharlie boundary measurement was 1,778 ms per full step. The original 1.024 ms prototype measured one corrected row sweep on a saved degree-8 shell.

## Boundary validation

On the native 32³ initial condition, the new evaluator filled 50,616 local copies of 22,104 distinct exterior cells. The largest relative discrepancy against direct evaluation of the corrected spherical expansion was 4.63 × 10⁻¹⁵. The largest relative change from the old 27-point Gauss mean was 3.60 × 10⁻⁸. Degree-8 cell-mean errors against independent Gauss quadrature converged at order 6.07 on the finest refinement. On the 64³→128³ index-3 polytrope, the measured orders were 3.948 for potential, 3.905 for acceleration and 3.942 for boundary flux. [Boundary discretization](../../src/multigrid_gravity/README.md)

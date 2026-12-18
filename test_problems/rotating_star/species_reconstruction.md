# Why the rotating-star species references changed

The first species used a different interpolation rule solely because of its field index. In the affected path, the angular-momentum field range included the first species by one slot, selecting minmod for it while the other species used piecewise parabolic reconstruction (PPM). The correction applies the same reconstruction rule to each species. Octo-Tiger reconstructs mass fractions and normalizes their sum at the face, so changing the first species can also change the interface value and error norm of the second. [Hydro correctness PR #501](https://github.com/STEllAR-GROUP/octotiger/pull/501) · [Face normalization](../../octotiger/unitiger/physics_impl.hpp)

## What the stellar references record

The angular-momentum-correction-off rotating-star test compares the numerical species densities with the equilibrium seed. The reported L₁ and L₂ are volume mean absolute and root-mean-square errors. These are the values surrounding the historical PPM update. The subsequent gravity and shared-potential updates have their own baselines. [Reference change](https://github.com/STEllAR-GROUP/octotiger/commit/33c619dc94a063dd01f8153ce66c83f179e12cb1)

| Second-species error | Before PPM correction | After PPM correction | Relative change |
|---|---:|---:|---:|
| Grid 8, ideal gas, L₁ | 9.203075 × 10⁻¹³ | 7.825153 × 10⁻¹³ | −14.97% |
| Grid 8, ideal gas, L₂ | 3.307571 × 10⁻¹² | 3.102085 × 10⁻¹² | −6.21% |
| Grid 8, WD EOS, L₁ | 8.687667 × 10⁻¹³ | 7.029869 × 10⁻¹³ | −19.08% |
| Grid 8, WD EOS, L₂ | 3.239063 × 10⁻¹² | 2.908642 × 10⁻¹² | −10.20% |
| Grid 16, ideal gas, L₁ | 5.472634 × 10⁻¹³ | 5.219349 × 10⁻¹³ | −4.63% |
| Grid 16, ideal gas, L₂ | 2.749800 × 10⁻¹² | 2.761273 × 10⁻¹² | +0.42% |

The original grid-16 control used the legacy CPU kernels, the same input and seed, and two builds differing only in the first-species selector. The second-species maximum error decreased slightly, from 5.592457 × 10⁻¹¹ to 5.592384 × 10⁻¹¹. On grid 8 the maximum rose slightly, from 5.175567 × 10⁻¹¹ to 5.175639 × 10⁻¹¹. We recovered the grid-8 errors from both historical Silo snapshots against the same saved analytic target. At both resolutions all three reported errors for the other eleven fields were identical at the solver’s printed precision. [All field norms](species_ppm_norms.csv) · [Grid-16 control and expectation](https://github.com/STEllAR-GROUP/octotiger/commit/80b6d4929f492f6413d11deece273f9f6e78aba1)

The two grid-8 ideal-gas snapshots have the same 288 leaves and 147,456 cells. Their volume-weighted errors reproduce all 24 historical L₁ and L₂ entries for each snapshot. [Previous test data](https://github.com/dmarce1/octotiger-testdata/tree/c570ae2aad5000d2d882f0cd70f3090ff8401d3d) · [PPM test data](https://github.com/dmarce1/octotiger-testdata/tree/e75c1498bbc9eb886b4c5129982155209d420a57)

The WD rows use the full values recorded in the historical CMake expectations. The current regression matches fewer trailing digits for this trace species. [Original WD norms](https://github.com/STEllAR-GROUP/octotiger/blob/4ca5886b22b7089a6361726964865f35e6812709/test_problems/rotating_star/CMakeLists.txt) · [PPM WD norms](https://github.com/STEllAR-GROUP/octotiger/blob/d80d0bc4d2bc4fe12a0fc6e5ce3460ff4d4fec1f/test_problems/rotating_star/CMakeLists.txt)

The grid-8 ideal-gas rotating-star Silo snapshot was refreshed with PPM. Grid 16 tests printed norms and has no rotating-star Silo reference. The same data revision also added a separate large-Sod snapshot because that fixture has a different mesh from the small Sod test. The Sod file selection is a distinct correction. [Original test-data provenance](https://github.com/dmarce1/octotiger-testdata/blob/a5ba1b693e9163e94639a5caa01b181c062fdfc4/reconstruct-ppm-provenance.json)

## Accuracy against known interface values

Two species can exchange field indices without changing the underlying fluid. We tested this symmetry directly on MrCharlie with the optimized production reconstruction header from `33c619dc9` and its parent. The only change in that header is the endpoint of the angular-momentum field range. Both runs use the production face normalization, unit density and two complementary mass fractions. The scalar and native SIMD paths ran on the CPU. Block widths of 8 and 16 produced identical results. Plewa and Müller discuss consistent normalization of reconstructed species fractions. [Plewa and Müller (1999)](https://arxiv.org/abs/astro-ph/9807241)

For the smooth case we initialized exact cell averages of $X(z)=0.45+0.30\cos(2\pi z)$ and $1-X(z)$ over one wavelength. The table gives the mean absolute error in $X$ over the two one-sided face values per cell after normalization. Both runs place $X$ in the first species slot.

| Cells per wavelength | Previous selector | Corrected selector |
|---:|---:|---:|
| 32 | 1.2250 × 10⁻³ | 4.2568 × 10⁻⁴ |
| 64 | 2.8000 × 10⁻⁴ | 5.3130 × 10⁻⁵ |
| 128 | 6.6653 × 10⁻⁵ | 6.6203 × 10⁻⁶ |
| 256 | 1.6242 × 10⁻⁵ | 8.2573 × 10⁻⁷ |

At 256 cells the mean error fell by a factor of 19.7. The maximum error, at a smooth extremum, was 6.024 × 10⁻⁵ with both selectors. Swapping the two species changed a normalized face value by as much as 4.211 × 10⁻⁵ with the old selector at this resolution. With the corrected selector, swapping the labels back recovered identical face values at all four resolutions. A second case used a grid-aligned jump between mass fractions 0.2 and 0.8. Both selectors reproduced its one-sided limits to within 5.6 × 10⁻¹⁷. These measurements test spatial reconstruction directly. The stellar norms above also include time evolution, self-gravity and AMR.

For this manufactured case, the separate legacy CPU entry point already used PPM on the parent of `33c619dc9` with the angular-momentum correction disabled. Its normalized species values on both revisions agreed bit for bit with the corrected scalar SIMD output over all 3,840 face, profile and label-order combinations.

To repeat the interface comparison, run the following from the repository root with a configured CPU Kokkos build. The script uses the build’s compiler and flags, retrieves both headers from Git history, and writes per-resolution errors and label-swap differences to standard output. Pass `--grid 8` to repeat at the smaller block width. [Comparison script](species_faces/check.py) · [Production-kernel driver](species_faces/faces.cpp)

```sh
python3 test_problems/rotating_star/species_faces/check.py /path/to/cpu-kokkos-build > species_faces.csv
```

## Relation to #521

The corrected grid-16 second-species expectation was already in place before #521. The eight subsequent discrepancies on #521’s first parent came from the gravity dipole correction in #509. With PPM still enabled, reversing the dipole change alone recovered every printed value in the archived grid-16 PPM run. The #521 flux change then moved all eight norm pairs again. [Grid-16 values and analytic gravity checks](../wd_equilibrium/shared_potential.md#grid-16-ideal-gas-rotating-star)

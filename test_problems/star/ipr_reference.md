# IPR star at step 11

The LEGACY [IPR star test](CMakeLists.txt) checks the state sampled on
the face that limits the timestep. The [flux kernel](../../octotiger/unitiger/hydro_impl/flux.hpp)
records the maximum wave speed `a` on that face and two reconstructed
states. The [step log](../../src/node_server_actions_3.cpp) reports their
densities as `ur` and `ul` and their speeds (momentum magnitude divided by
density) as `vr` and `vl`, respectively.

## Why the references changed

Two flux corrections separate the original reference from the new one.

1. [PR #521](https://github.com/STEllAR-GROUP/octotiger/pull/521)
   (`9819b2862`) computes the gravitational energy flux from the mass
   flux and a shared face potential. This removes potential energy
   transport at zero mass flux and changes the gas energy update.
2. `09daf86fb` enforces `inflow_bc=false` on the computed physical face
   flux. Clipping the ghost velocity alone still let the Riemann solver
   transport mass inward. The corrected flux affects subsequent states
   and which face limits the timestep.

All runs used [star.ini](star.ini) and started with identical values for
the ten fields checked by the SILO test. We used the same Silo browser
settings (`-x 1.0 -R 1.0e-11`) for all comparisons.

### Time, wave speed and sampled state

The `TS11_dt_regex` check covers both elapsed simulation time `t` and the
last timestep `dt`. The other three checks cover `a`, `ur` and `vr`.
Restoring just the pre-#521 flux on `e05b73816` reproduced all four old
expectations. With the shared potential, the gas energy update changed
the reconstructed flow and the wave speed. All four old checks failed
and all four updated checks passed. These four expectations match
[PR #526](https://github.com/STEllAR-GROUP/octotiger/pull/526). The
subsequent outflow fix left these numbers unchanged at printed precision.

| Solver | `t` | `dt` | `a` | `ur` | `vr` |
| --- | --- | --- | --- | --- | --- |
| `e05b73816` with pre-#521 flux | `7.352407e+00` | `6.715320e-01` | `9.307077e-01` | `1.680619e-02` | `6.075094e-02` |
| `e05b73816`, `09daf86fb` and `503cb23fa` | `7.386711e+00` | `6.749855e-01` | `9.259458e-01` | `1.705184e-02` | `6.542483e-02` |

The lower wave speed allows a longer timestep. Both rows satisfy the
CFL condition for the limiting cell to the printed precision, with
`dt × a ≈ 0.4 × 1.5625 = 0.625`. The change in `t` accumulates across steps.

### `ul`, `vl` and the final snapshot

Only the reference set in the last column passed the `ul` and `vl`
checks and the `star_with_eos_ipr.silo` comparison for each row.

| Solver | `ul` | `vl` | Leaves with net inflow | Passing reference |
| --- | --- | --- | --- | --- |
| `e05b73816` with pre-#521 flux | `1.680619e-02` | `6.075094e-02` | 56 of 176 | Original (`edc3af84` data) |
| `e05b73816` | `1.705184e-02` | `6.542483e-02` | 56 of 176 | [#526](https://github.com/STEllAR-GROUP/octotiger/pull/526) (`a5ba1b69` data) |
| `09daf86fb` and `503cb23fa` | `1.631183e-02` | `4.069777e-02` | 0 of 176 | Updated |

Between `e05b73816` and `09daf86fb` the sum of final leaf
`rho_1_outflow` changed from `-2.789729e-11` to zero. Both runs printed
`dt = 6.749855e-01` and `a = 9.259458e-01`. The reported cell changed
from `(0.78125, -0.78125, -0.78125)`, dimension 0, to
`(-0.78125, -0.78125, 2.34375)`, dimension 2. The snapshot also changed.
For example, the SILO comparison against #526 reported 38,960 differences
in gas energy. The ten final fields matched bit for bit between
`09daf86fb` and `503cb23fa`.

## Verification

A fresh grid-8 CPU Release run passed all 10 IPR tests, including the
simulation, all seven step-11 checks, the SILO comparison and cleanup.
All seven expressions matched the step-11 line itself. The ten final
fields matched the pinned snapshot bit for bit.

## Reproduction

For the pre-#521 control, use a disposable checkout of `e05b73816` and restore
only the two hydro flux headers from `de83c674b`, the first parent of #521.

```sh
git diff 9819b2862 de83c674b -- octotiger/unitiger/hydro_impl | git apply
```

Run the following from the source root for that control, clean checkouts
of the listed revisions with their original references, and the updated
checkout. The matched runs used GCC 13.3, HPX 2.0, glibc 2.43, one
locality and three HPX workers. The intermediate references are from
`6b1f5179f` in #526.

```sh
git submodule update --init octotiger-testdata
build=$(mktemp -d)
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-march=native \
  -DOCTOTIGER_WITH_CXX20=ON -DOCTOTIGER_WITH_TESTS=ON \
  -DOCTOTIGER_WITH_GRIDDIM=8 -DOCTOTIGER_WITH_FAST_FP_CONTRACT=OFF \
  -DOCTOTIGER_TESTDATA_DIR="$PWD/octotiger-testdata"
cmake --build "$build" --target octotiger -j2
export HPX_NUM_WORKER_THREADS=3 OMP_NUM_THREADS=1
ctest --test-dir "$build" -j1 --no-tests=error \
  -R '[Ii][Pp][Rr]'
```

To retain the outputs, add `-FC '.*'` to CTest. This keeps
`star_eos_ipr_legacy.txt` and
`final.silo.data/0.silo` under `$build/test_problems/star`. The reference
is the unmodified data file from the `503cb23fa` run. The input,
command and file hashes are recorded in
[the test-data provenance file](../../octotiger-testdata/ipr_star_reference_provenance.json).

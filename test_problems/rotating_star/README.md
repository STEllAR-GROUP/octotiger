# Rotating-star tau regressions

The grid-8 `tau_regex` checks in [CMakeLists.txt](CMakeLists.txt) compare
the volume-averaged absolute error (L1) and RMS error in `tau`. For each
equation of state, LEGACY and VC printed the same norms using
[rotating_star.ini](rotating_star.ini).
The tables compare the same saved logs against each reference. Fresh
LEGACY and VC runs also passed the updated `tau_regex` checks for both
equations of state (8/8 tests per run including setup and cleanup).

With `inflow_bc=false`, clipping the ghost velocity still allowed the
Riemann solver to return an inward mass flux. Commit `09daf86fb` blocks
that flux and the associated transport of `tau` at physical outflow faces.

## Ideal gas (default)

The original reference predated two changes.
[PR #521](https://github.com/STEllAR-GROUP/octotiger/pull/521)
(`9819b2862`) computes the gravitational energy flux from the mean face
potential and the mass flux. A face with zero mass flux now transports
zero gravitational energy. This changed the gas energy update and shifted
both norms. Restoring just the old flux on `e05b73816` reproduced the
original pair. The outflow fix then changed only the printed L1.

| Solver | L1 | RMS | Original | [#526](https://github.com/STEllAR-GROUP/octotiger/pull/526) | Updated |
| --- | --- | --- | --- | --- | --- |
| `e05b73816` with pre-#521 flux | `1.377745e-05` | `8.245744e-05` | Pass | Fail | Fail |
| `e05b73816` | `1.403754e-05` | `8.648224e-05` | Fail | Pass | Fail |
| `09daf86fb` | `1.403770e-05` | `8.648224e-05` | Fail | Fail | Pass |

The outflow fix reduced the number of leaves with net inward `tau` flow
from 128 of 288 to zero. Total `tau_outflow` went from `-4.554890e-09`
to zero. Dividing the removed inflow by the domain volume of 27 gives
`1.68700e-10`, close to the measured L1 increase of `1.68759e-10`.

## White dwarf

| Solver revision | L1 | RMS | Leaves with net inward `tau` | Original check | Updated check |
| --- | --- | --- | --- | --- | --- |
| `e05b73816` (parent) | `6.103896e-04` | `4.523953e-03` | 128 of 288 | Pass | Fail |
| `09daf86fb` (outflow fix) | `6.103898e-04` | `4.523953e-03` | 0 of 288 | Fail | Pass |

Summing the final leaf `tau_outflow` values gave `-4.555062e-09` before
the fix and zero afterward. The removed inflow divided by the domain
volume of 27 is `1.68706e-10`, close to the measured L1 increase of
`1.68765e-10`. The old reference included material entering through an
outflow boundary. Only the expected L1 value changes.

## Reproduction

For the ideal-gas control, start in a disposable checkout of `e05b73816`
and restore just the two hydro flux headers from `de83c674b`, the first
parent of #521.

```sh
git diff 9819b2862 de83c674b -- octotiger/unitiger/hydro_impl | git apply
```

Build the control and run the first CTest command (ideal gas). Repeat
with both CTest commands on clean checkouts of `e05b73816` and `09daf86fb`
(original references), then on the updated checkout. The intermediate
ideal-gas reference comes from `6b1f5179f` (#526).

The matched runs used GCC 13, HPX 2.0, glibc 2.43, LEGACY hydro and three
HPX workers on one locality
(`--hpx:threads=3 --hpx:bind=scatter --hpx:use-process-mask --hpx:localities=1`).
The generated `rotating_star.bin` had SHA-256
`daaf6087a6fe2d0440c255b2fa90b1d08c0fc6941db014a63a586a1731e4b477`.

```sh
build=$(mktemp -d)
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-march=native \
  -DOCTOTIGER_WITH_CXX20=ON -DOCTOTIGER_WITH_TESTS=ON \
  -DOCTOTIGER_WITH_GRIDDIM=8 -DOCTOTIGER_WITH_FAST_FP_CONTRACT=OFF
cmake --build "$build" --target gen_rotating_star_init octotiger -j3
export HPX_NUM_WORKER_THREADS=3 OMP_NUM_THREADS=1
ctest --test-dir "$build" -j1 --no-tests=error --output-on-failure \
  -R '^test_problems\.cpu\.rotating_star_(legacy|vc)\.tau_regex$'
ctest --test-dir "$build" -j1 --no-tests=error --output-on-failure \
  -R '^test_problems\.cpu\.eos_wd\.rotating_star_(legacy|vc)\.tau_regex$'
```

The tests share output files, so run them serially. To inspect the flux
totals, select one kernel at a time and add `-FC '.*'` to the CTest command.
Sum `tau_outflow` over the leaves in
`$build/test_problems/rotating_star/final.silo.data/0.silo` before running
the next kernel.

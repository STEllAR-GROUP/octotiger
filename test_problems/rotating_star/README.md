# White dwarf rotating-star regression

The grid-8 WD `tau_regex` in [CMakeLists.txt](CMakeLists.txt) checks the
volume-averaged absolute error and RMS error in `tau`. With
`inflow_bc=false`, clipping the ghost velocity still allowed the Riemann
solver to return an inward mass flux. Commit `09daf86fb` blocks that flux
and the associated transport of `tau` at physical outflow faces.

## Matched measurements

LEGACY and VC gave the same printed results with [rotating_star.ini](rotating_star.ini).
The last two columns compare the same saved logs against each version of
the CTest expression. Fresh CTest runs with the updated reference also
passed for both kernels, including setup and cleanup (8/8 tests).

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

Run these commands from the source root at each revision, using a fresh
build directory for each. The matched runs used GCC 13, HPX 2.0, glibc
2.43, LEGACY hydro and three HPX workers on one locality
(`--hpx:threads=3 --hpx:bind=scatter --hpx:use-process-mask --hpx:localities=1`).
The generated `rotating_star.bin` had SHA-256
`daaf6087a6fe2d0440c255b2fa90b1d08c0fc6941db014a63a586a1731e4b477`.

```sh
build="$PWD/build-$(git rev-parse --short HEAD)"
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-march=native \
  -DOCTOTIGER_WITH_CXX20=ON -DOCTOTIGER_WITH_TESTS=ON \
  -DOCTOTIGER_WITH_GRIDDIM=8 -DOCTOTIGER_WITH_FAST_FP_CONTRACT=OFF
cmake --build "$build" --target gen_rotating_star_init octotiger -j3
export HPX_NUM_WORKER_THREADS=3 OMP_NUM_THREADS=1
ctest --test-dir "$build" -j1 --no-tests=error --output-on-failure \
  -R '^test_problems\.cpu\.eos_wd\.rotating_star_(legacy|vc)\.tau_regex$'
```

The tests share output files, so run them serially. To inspect the flux
totals, select one kernel at a time and add `-FC '.*'` to the CTest command.
Sum `tau_outflow` over the leaves in
`$build/test_problems/rotating_star/final.silo.data/0.silo` before running
the next kernel.

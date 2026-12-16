# Grid-8 stellar references after the potential flux change

[PR #521](https://github.com/STEllAR-GROUP/octotiger/pull/521) changed the
potential-energy flux at each face quadrature point. The previous HLL flux
could diffuse a jump in density times potential even with zero mass flux.
Its divergence enters the gas-energy update. Multiplying the sum of the
species mass fluxes by the mean specific potential gives zero transport
at zero mass flux. The [stationary-face and stellar checks](https://github.com/STEllAR-GROUP/octotiger/blob/6b1f5179f17977ca749d8b916460c22aee09fced/test_problems/wd_equilibrium/shared_potential.md)
show the effect on heating and stellar profiles.

The grid-8 log checks in `rotating_star/CMakeLists.txt` and
`star/CMakeLists.txt` use the published expectations from
[PR #526](https://github.com/STEllAR-GROUP/octotiger/pull/526) (`529ce8350`,
test data `a5ba1b693`). The data include the three SILO files below and
generation records. Grid-16 expectations and comparison tolerances are
unchanged.

## Matched CPU runs

Both builds used `fmm_bugfix` at `0a369bb8b` and the original data
`edc3af84e`. The control replaced only the two flux headers from the
PR #521 merge (`9819b2862`) with their first-parent versions (`de83c674b`).
The FMM code, inputs and pass criteria were the same. The rotating-star
seeds in all three runs had SHA-256 `daaf6087a6fe2d0440c255b2fa90b1d08c0fc6941db014a63a586a1731e4b477`.

| Case and example quantity | Original expectation, matched by control | Shared potential | Failures with original expectations |
| --- | ---: | ---: | ---: |
| Rotating star, density L1, `rotating_star_without_am.silo` | 3.173837e-5 | 3.145389e-5 | 9 norms and 1 SILO check each for Vc and legacy |
| Rotating WD, gas energy L1 | 1.282294e-3 | 1.282223e-3 | Gas energy and second species norms for each backend |
| IPR star, step 11 dt, `star_with_eos_ipr.silo` | 0.6715320 | 0.6749855 | 6 log checks and 1 SILO check |
| Cold WD, final time (s), `wd_equilibrium_1msun_grid8.silo` | 0.0612466880828726 | 0.0612909690764401 | 1 SILO check |

All 74 stellar tests passed with the previous flux and original data.
The cold WD control timed out once under CPU contention. Its simulation, field
comparison and physics check passed on retry with separate cores, the
same two workers and the same 280-second simulation timeout.

With the shared potential, 172 of 204 CPU tests passed against the original
expectations. All 32 failures were in the table above. With the matched
expectations and the same executable and libraries, all 204 tests passed. The relative SILO tolerances remained 1e-12 for
the rotating star and cold WD and 1e-11 for the IPR star. All ten cold WD
physics checks passed in each run. The two shared-potential runs produced
identical physics metrics.

## Reproduce the matched flux control

Use a disposable checkout at `c27e599f7` on the FMM branch with the
test-data submodule initialized and both data commits available. The local run used
GCC 13.3, HPX 2.0, Vc, shared Silo 4.12.1 and NumPy 1.26.4. A launcher
selected the glibc 2.43 loader, libc and libm for the simulations on
MrCharlie. Use the same math runtime throughout. The cold WD is sensitive
to rounding of `asinh`. The fixtures used four HPX workers except where the
test specifies two.

For the local runs, the generated CTest `browser -E` lists also excluded
the fields covered by [AGENTS.md](../AGENTS.md) and their outflows.
The full suite used a temporary SILO reader and checker that skip those
fields for the ghost and restart test only. The stellar runs used the
normal reader. The commands below reproduce the stellar comparison on
a machine with the reference runtime and the same exclusions.

```bash
set -euo pipefail
export CC=gcc-13 CXX=g++-13 HPX_NUM_WORKER_THREADS=4 HPX_USE_GUARD_PAGES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
tmp=$(mktemp -d)
mkdir "$tmp/old"
git -C octotiger-testdata archive edc3af84e | tar -x -C "$tmp/old"
git restore --source=0a369bb8b -- test_problems/{rotating_star,star}/CMakeLists.txt
for rev in de83c674b 9819b2862; do
  git restore --source="$rev" -- octotiger/unitiger/hydro_impl/{flux,flux_kernel_templates}.hpp
  cmake -S . -B "$tmp/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-march=native \
    -DCMAKE_POLICY_DEFAULT_CMP0119=NEW -DOCTOTIGER_WITH_CXX20=ON -DOCTOTIGER_WITH_Vc=ON \
    -DOCTOTIGER_WITH_TESTS=ON -DOCTOTIGER_WITH_GRIDDIM=8 -DOCTOTIGER_THETA_MINIMUM=0.34 \
    -DOCTOTIGER_TESTDATA_DIR="$tmp/old"
  cmake --build "$tmp/build" --parallel 4
  status=0
  ctest --test-dir "$tmp/build" --parallel 1 --no-tests=error \
    -R 'rotating_star|star[.]eos_ipr|wd_equilibrium' --output-junit "$tmp/$rev.xml" || status=$?
  # Check the original data for 0 failures before #521 and 32 after.
  python3 - "$tmp/$rev.xml" "$rev" "$status" <<'PY'
import sys
from xml.etree import ElementTree
suite = ElementTree.parse(sys.argv[1]).getroot()
assert suite.get("tests") == "74" and suite.get("skipped") == "0"
expect = ("0", "0") if sys.argv[2] == "de83c674b" else ("32", "8")
assert (suite.get("failures"), sys.argv[3]) == expect
PY
done
git restore --source=HEAD -- test_problems/{rotating_star,star}/CMakeLists.txt
cmake -S . -B "$tmp/build" -DOCTOTIGER_TESTDATA_DIR="$PWD/octotiger-testdata"
ctest --test-dir "$tmp/build" --parallel 1 --no-tests=error --output-on-failure
```

## AMR branch verification

[The first Actions run on #538](https://github.com/STEllAR-GROUP/octotiger/actions/runs/49676420783)
at `3fdb81493` failed the same 32 checks listed above. All eight AMR tests
passed. Replaying the 74 stellar tests with the same AMR executable on
MrCharlie and the grid-8 expectations from `c27e599f7` gave 74 passes.
The cold WD run needed a retry on two separate cores after CPU contention.
The 280-second timeout and all comparison tolerances stayed unchanged.
The IPR test still requires [192 coarse–fine faces at step 11](amr/README.md).

To compare the original and updated expectations on the AMR branch, use
separate clean checkouts of `3fdb81493` and this change on Ubuntu 26.04.
In each checkout run `bash .github/ci/test_octotiger.sh`. The script checks
out the pinned data and runs the full CPU suite. The two revisions use
the same solver and differ only in the references and documentation.

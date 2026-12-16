# Grid-8 stellar checks on the boundary exchange branch

[PR #521](https://github.com/STEllAR-GROUP/octotiger/pull/521) changed how the
hydro solver transports gravitational potential energy. The old HLL flux
could diffuse a jump in density times potential across a stationary face
with zero mass flux. The new flux multiplies the numerical species mass
flux sum by the mean specific potential at each face quadrature point.
That gives zero transport in this case. The flux divergence contributes to
the gas-energy update, so the stellar solutions change. See the
[stationary-face and stellar heating measurements](https://github.com/STEllAR-GROUP/octotiger/blob/6b1f5179f17977ca749d8b916460c22aee09fced/test_problems/wd_equilibrium/shared_potential.md).

The grid-8 norms in `rotating_star/CMakeLists.txt`, the IPR step-11
values in `star/CMakeLists.txt` and the two SILO files below come from
[PR #526](https://github.com/STEllAR-GROUP/octotiger/pull/526)
(`529ce8350`, data `a5ba1b693`). The [192-face assertion](README.md),
grid-16 values and relative tolerances stay unchanged.

## Matched Queen Bee A100 runs

The release (`ddbf5507e`, job 1265768) and the standalone boundary
branch (`21acee010`, job 1265770) agreed on all 563 shared outcomes
using the original expectations and data `edc3af84e`. All seven extra
boundary checks passed. Job 1265769 ran the same 217 stellar tests on
`21acee010` with only the two flux headers restored from `de83c674b`,
the first parent of the #521 merge `9819b2862`.

| Case and diagnostic | Previous flux | Shared potential | Failures with shared potential and original expectations |
| --- | ---: | ---: | --- |
| Rotating star, density L1 | 3.173837e-5 | 3.145389e-5 | Nine norms and `rotating_star_without_am.silo` on nine configurations |
| Rotating WD, gas energy L1 | 1.282294e-3 | 1.282223e-3 | Gas energy and second species on five configurations |
| IPR star, step 11 dt | 0.6715320 | 0.6749855 | Six log checks and `star_with_eos_ipr.silo` |

The previous flux restored 105 of the 107 failing checks, including all SILO
comparisons. Two IPR checks still failed. The old solver reported
`ul = 0.01365093` and `vl = 0.03210251` at a different limiting face
from the archived run. All three repeats in job 1265773 agreed.
All three release runs with the same two header substitutions
(job 1265784) selected the same face and reproduced both failures.
With the shared potential both branches reported
`ur = ul = 0.01705184` and `vr = vl = 0.06542483` at step 11.

With the published grid-8 expectations, each unchanged executable
passed all 217 stellar checks in a separate CTest directory. Both
original runs passed 110 of 217 with the previous expectations.
A clean build with the two updated test definitions and `a5ba1b693`
(job 1265783) passed 570 of 570 tests, including both analytic AMR
checks. All six supplemental mixed-level Sod runs passed. The four
Kokkos CUDA hydro runs used `AMR_OPTIMIZED` and `AMR_CUDA`, each with
local and packed exchange. Each reported 128 coarse-fine faces and
4,320 GPU hydro calls. Their norms and saved fields agreed with the
legacy CPU control.

## Reproduction

In a disposable checkout of this update, initialize the data submodule
with its full history. Use Bash and the same GCC 13.2, CUDA 12.9,
Kokkos CUDA, HPX, HPXKokkos, CPPuddle, Vc and Silo installation for
all builds. Set `CXX` to the Kokkos `nvcc_wrapper` and `BROWSER` to a
Silo browser that excludes the fields specified by [AGENTS.md](../../AGENTS.md)
and their outflows. The rotating star and IPR field checks use relative
tolerances of 1e-12 and 1e-11 respectively.

```bash
set -euo pipefail
export HPX_USE_GUARD_PAGES=0 HPX_NUM_WORKER_THREADS=8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
tmp=$(mktemp -d)
mkdir "$tmp/old"
git -C octotiger-testdata archive edc3af84e | tar -x -C "$tmp/old"
run_case() {
  local name=$1 data=$2
  shift 2
  cmake -S . -B "$tmp/$name" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_FLAGS="-march=x86-64-v3 -ffp-contract=off -DCPPUDDLE_HAVE_CUDA -DCPPUDDLE_HAVE_KOKKOS" \
    -DCMAKE_CUDA_FLAGS="-DCPPUDDLE_HAVE_CUDA -DCPPUDDLE_HAVE_KOKKOS" \
    -DCMAKE_CUDA_STANDARD=20 -DCMAKE_CUDA_ARCHITECTURES=80 -DOCTOTIGER_CUDA_ARCH=sm_80 \
    -DOCTOTIGER_WITH_CXX20=ON -DOCTOTIGER_WITH_FAST_FP_CONTRACT=OFF \
    -DOCTOTIGER_ARCH_FLAG=-march=x86-64-v3 -DOCTOTIGER_THETA_MINIMUM=0.34 \
    -DOCTOTIGER_WITH_CUDA=ON -DOCTOTIGER_WITH_KOKKOS=ON -DOCTOTIGER_WITH_Vc=ON \
    -DOCTOTIGER_WITH_HYDRO_HOST_HPX_EXECUTOR=ON \
    -DOCTOTIGER_WITH_MONOPOLE_HOST_HPX_EXECUTOR=ON \
    -DOCTOTIGER_WITH_MULTIPOLE_HOST_HPX_EXECUTOR=ON \
    -DOCTOTIGER_KOKKOS_SIMD_LIBRARY=KOKKOS -DOCTOTIGER_KOKKOS_SIMD_EXTENSION=AVX \
    -DOCTOTIGER_WITH_GRIDDIM=8 -DOCTOTIGER_WITH_MAX_NUMBER_FIELDS=15 \
    -DOCTOTIGER_WITH_RADIATION=ON -DOCTOTIGER_WITH_TESTS=ON \
    -DOCTOTIGER_WITH_SCF_TESTS=ON -DOCTOTIGER_WITH_BLAST_TEST=ON \
    -DOCTOTIGER_TESTDATA_DIR="$data" -DSilo_BROWSER="$BROWSER"
  cmake --build "$tmp/$name" --parallel 4
  local rc=0
  ctest --test-dir "$tmp/$name" --parallel 1 --timeout 1200 --no-tests=error \
    --output-junit "$tmp/$name.xml" "$@" || rc=$?
  echo "$name CTest exit $rc"
  if [[ "$name" = updated ]]; then return "$rc"; fi
}
git restore --source=21acee010 -- test_problems/{rotating_star,star}/CMakeLists.txt
git restore --source=de83c674b -- octotiger/unitiger/hydro_impl/{flux,flux_kernel_templates}.hpp
run_case previous "$tmp/old" -R 'rotating_star|star[.]eos_ipr'
git restore --source=21acee010 -- octotiger/unitiger/hydro_impl/{flux,flux_kernel_templates}.hpp
run_case shared "$tmp/old"
git restore --source=HEAD -- test_problems/{rotating_star,star}/CMakeLists.txt
run_case updated "$PWD/octotiger-testdata"
```

## Separate CPU-only cold white dwarf

The CUDA configuration omits the cold WD application. The published
data update also changes `wd_equilibrium_1msun_grid8.silo`. We checked it
on MrCharlie with the solver at `c5ae18f79` (identical solver sources
through `21acee010`), the glibc 2.43 reference runtime, GCC 13.3,
`-march=native`, Release, Vc, grid 8 and two HPX workers. All ten
physics checks passed throughout. The table counts SILO difference
lines at the existing 1e-12 threshold. A dash indicates an untested pair.

| Flux | AMR pair limiter | Final time in seconds | Original `edc3af84e` | Published `a5ba1b693` |
| --- | --- | ---: | ---: | ---: |
| Previous | Off | 0.0612466881 | 0 | — |
| Shared | Off | 0.0612909691 | 4,008,816 | 0 |
| Previous | On | 0.0612466881 | 1,854,763 | — |
| Shared | On | 0.0612909691 | 4,009,680 | 1,991,133 |

These controls isolate the two changes. The release also matched
`a5ba1b693`. Commit `df0b3f4dd` limits opposite interpolated children
together when interpolation leaves a child with nonpositive density or
internal energy. It retains the parent mean. The cold profile in
`boundary_exchange` checks both properties. In a diagnostic run that
required positive density and internal energy at every donor, 37,848
pairs still needed limiting. Keeping the limiter preserves this correction.
An independent run reproduced the limited fields with zero differences
and identical physics metrics. A third run passed all four CPU WD CTests
using the updated snapshot in [test data `ebf882638`](https://github.com/dmarce1/octotiger-testdata/commit/ebf8826384968bde5da13c15b956c8a0e72dfff2).
Only this snapshot and its provenance differ from the data used by
job 1265783. The CUDA build reads neither file.

On native glibc 2.39 the original field comparison failed despite
passing the physics checks. See the [math-library comparison](https://github.com/dmarce1/octotiger-testdata/blob/a5ba1b693e9163e94639a5caa01b181c062fdfc4/wd_equilibrium_provenance.json)
for the sensitivity of the cold model to rounding in `asinh`.

To repeat these historical controls, use `779eb92ad` and the flux header swaps above,
with CUDA and Kokkos off. For the two runs with the limiter off remove
only the call to `limit_amr_hydro_pairs<double>` in `src/grid_amr.cpp`
in the disposable checkout. Restore it for the other two runs.
Use the [reference runtime and build instructions](https://github.com/dmarce1/octotiger-testdata/blob/a5ba1b693e9163e94639a5caa01b181c062fdfc4/wd_equilibrium_provenance.json)
with radiation compiled in, disabled in the input. Run in a fresh
directory per build with NumPy and shared Silo available. Set OLD_DATA
and PUBLISHED_DATA to checkouts of the two data commits in the table.
Set UPDATED_DATA to the checkout at `ebf882638`.

```bash
"$LOADER" --library-path "$GLIBC_PAIR" "$BUILD/octotiger" \
  --hpx:threads=2 --hpx:bind=none --hpx:localities=1 \
  --config_file="$SRC/test_problems/wd_equilibrium/equilibrium.ini"
python3 "$SRC/test_problems/wd_equilibrium/validate.py" --initial X.0.silo \
  --final final.silo --output metrics.json --silo-library "$SILO_LIBRARY"
for data in "$OLD_DATA" "$PUBLISHED_DATA" "$UPDATED_DATA"; do
  "$BROWSER" --proper-exit-code -e diff -q -x 1.0 -R 1.0e-12 \
    -E 'idle_rate,locality,/_hdf5libinfo,/_silolibinfo' \
    "$data/wd_equilibrium_1msun_grid8.silo" final.silo.data/0.silo 2>&1 |
    awk '/[.]vals|appears only in file/ {n++} END {print n+0}'
done
```

## Reproducing the cold model on glibc 2.39

The initial gas energy is sensitive to the rounded value of `asinh(x)`
in the degenerate pressure. Two terms of order `x` cancel to leave a
result of order `x^5`. At block 10107, cell 479, the argument was
`0x1.4e6cce599dae5p-4`. The system function on glibc 2.39 returned
`0x1.4e0df8c3a89dap-4`. The reference runtime and an independent
binary128 calculation rounded to binary64 gave `0x1.4e0df8c3a89dbp-4`.
The resulting pressures reproduce the stored gas energies on each runtime.

On MrCharlie, the pre-fix solver (`779eb92ad`) produced 10,166 different
initial values, all in gas energy, and 198,003 final SILO difference
lines against `ebf882638` at 1e-12. Substituting only the correctly
rounded scalar function on glibc 2.39 changed 10,884,865 of 46,587,000
calls. Both snapshots then matched the glibc 2.43 run bit for bit on
all 4,341,760 supported field values per snapshot.

CPU builds with strict floating-point flags and a compatible GCC or
Clang toolchain use [CORE-MATH binary64 asinh](../../third_party/core-math/README.md)
in `ztwd_pressure` and legacy hydro's `physics::deg_pres`. The two
small-argument branches, reference data and tolerances are unchanged.
The integrated solver matched the published fields bit for bit on
both runtimes. To repeat the native check, configure the CPU build
above with the pinned data and run without a loader override.

```bash
ctest --test-dir "$BUILD" --no-tests=error --parallel 1 \
  -R 'wd_equilibrium|wdeos_sound_speed' --output-on-failure
```

## Isolating CPU power rounding in the cold model

The scalar `asinh` fix at `a8e6331f7` resolves the initial gas energy
difference. Changing just scalar `pow` from glibc 2.39 to 2.28 during
a MrCharlie replay of that commit still changed the evolved result.
The cold EOS uses the binary64 exponent `1.0 / 3.0` for density,
5 for small arguments, and the adiabatic index and its inverse for
thermal energy conversion. All four returned different results for
some operands. For example, at `0x1.373f556b86f47p-5` raised to
`1.0 / 3.0`, the modern library returned `0x1.583f94c68d0ffp-2`,
one unit in the last place below the older library.

| MrCharlie CPU replay with the same grid-8 input and data at `ebf882638` | Initial differences in bits | Final differences in bits | SILO difference lines at 1e-12 |
|---|---:|---:|---:|
| `a8e6331f7` with system glibc 2.39 | 0 | 0 | 0 |
| `a8e6331f7` with only glibc 2.28 pow | 0 | 1,601,116 | 119,770 |
| Reproducible WD powers with either library | 0 | 0 | 0 |

The initial comparison uses the native run. The final comparison
uses the published reference, with 4,341,760 supported values in each
snapshot. The ten physics checks passed throughout. The glibc 2.28
numbers are from an isolated replay using Ubuntu 2.28-0ubuntu1
`libm-2.28.so`, SHA256
`9f12319bfc491e12a0fb944d517b4e3496b02e2d91b5f124db12fefde12f519c`.
The archived implementation was substituted only for scalar `pow` in
the solver. The comparisons and other checks used the native runtime.

Strict CPU builds use the [same evaluation order](../../third_party/arm/README.md)
for the scalar WD powers on both libraries. This targets
reproducibility within binary64 accuracy. At some nearly halfway
arguments the older result is closer to the exact mathematical value.
The unchanged CTest command above runs the pressure and power checks,
model, three-step evolution, snapshot and physics comparisons.

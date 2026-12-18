# Marshak wave regression at t = 1

`profile.dat` holds the four evolving fields of the level-2, 8³-cell block
test. Each row gives `egas tau er fx` at one x cell center, ordered from
x = −0.96875 to +0.96875 with spacing 0.0625. The inflow is planar.
`profile.cpp` compares all 32,768 zones, including every transverse copy,
with the same relative difference criterion as the SILO browser. The
unchanged external file `octotiger-testdata/marshak.silo` still supplies
the other fields and mesh. Its SHA-256 is
`44ea1b592dccc4805f938f84fd43cf39d20d4152b994e7e9cb991396463eaa1f`.

## Analytic Newton source solve

The [implicit solver](PD-ARS.md#newton-solve-for-the-energy-exchange)
now tries Newton before bisection. The previous Marshak run used pure
bisection. Both accept a residual within 10⁻⁹ times the smaller energy
reservoir. The two methods can stop at different iterates, and these
small changes accumulate over many stages. We updated `profile.dat`
and kept the criterion |new − ref| > 10⁻¹² (1 + |new| + |ref|).

Both builds used `6c04fc67d` with CUDA source batching on MrCharlie.
The scalar solver in the first build matches that commit. The second adds
Newton. The SHA-256 prefixes of `cpu_kernel.hpp` and `source_solve.hpp`
were `3312cfa48ef8` and `69318a630b18` before, `bfb2bbe736f4` and
`7ca3bf675789` after. Both used GCC 13, Release, FP contraction off,
the same `marshak.ini` and four HPX workers.

Each entry gives the number of mismatches out of 32,768 cells and the
maximum absolute error against the original profile where it failed.

| Field | Bisection | Newton |
| --- | ---: | ---: |
| egas | 0 | 4,096 / 1.60808522e−9 |
| tau | 0 | 5,120 / 7.91327892e−10 |
| er | 0 | 4,096 / 1.17147070e−9 |
| fx | 0 | 3,072 / 5.17726972e−11 |

An independent single-cell check uses stationary material, E₀ = 2,
e₀ = 1, q₀ = 0.2 and both dimensionless opacities equal to one.
With q = q₀ (1 + 4E/3)/(2 + 4E/3) and β = q₀ − q, the root of
3E − 5 + β²/2 − βq = 0 is 1.6687020900921371 by high-precision
bisection. Newton gave 1.668702090092137. The old solver and the
new solver with zero Newton steps both gave 1.6687020901590586.
The [uniform relaxation check](imex.cpp) also passed against the
backward Euler solution on scalar, SIMD and CUDA.

To repeat the comparison, set `BUILD` to each build directory.
The last command checks the output against the original profile even
when CTest uses the updated reference.

~~~sh
git show 6c04fc67d:test_problems/marshak/profile.dat > old.dat
cmake --build "$BUILD" --target radiation_tests
OMP_NUM_THREADS=1 taskset -c 0-11 ctest --test-dir "$BUILD" \
  --output-on-failure -R '^test_problems.cpu.marshak.diff$'
run="$BUILD/test_problems/marshak"
"$run/marshak_profile_test" old.dat "$run/final.silo.data/0.silo"
~~~

All transverse copies agreed exactly. We stored 17 significant digits
per value. A fresh run passed the new profile check on all cells and
the unchanged external SILO comparison.

## Conservative M1 face correction

The profile in `ad2b43c48` differs from `862a71b51` because of the
[shared face correction](PD-ARS.md#conservative-face-correction).
The old profile reflects the unrestricted HLL pressure flux at the
steep front. Even if a cell receives enough energy from its other
faces, an individual face can transport too much momentum for its
energy budget. The new split uses one flux for both neighbors. It
retains the energy transfer when possible and produces two admissible
contributions. The [beam test](transport.cpp) checks the split against
hand-computed fluxes and confirms equal and opposite transfers.

On MrCharlie both revisions used GCC 13, Release, FP contraction off,
8³ interiors and the same level-2 input at t = 1 with four HPX threads.
The scalar run used the prescribed stationary opacity and bisection
sequence. To reproduce the original comparison, put the original
`test_problems/marshak/profile.dat` from `862a71b51` in both trees,
then repeat with the new profile on the new revision.

~~~sh
cmake --build "$BUILD" --target radiation_tests
OMP_NUM_THREADS=1 taskset -c 0-11 ctest --test-dir "$BUILD" -V -R '^test_problems.cpu.marshak.diff$'
~~~

The criterion was unchanged at |new − ref| > 1e−12 (1 + |new| + |ref|).
Each entry gives mismatches out of 32,768 zones and maximum absolute
difference against the original profile.

| Field | Original | New | New solver with only the face check disabled |
| --- | ---: | ---: | ---: |
| egas | 0 / 0 | 7,168 / 0.00102600 | 0 / 0 |
| tau | 0 / 0 | 9,216 / 0.000504823 | 0 / 0 |
| er | 0 / 0 | 7,168 / 0.00102318 | 0 / 0 |
| fx | 0 / 0 | 7,168 / 0.000141818 | 0 / 0 |

For the control build change only `const double speed = b.packet_speed;`
in `src/radiation/transport_simd.cpp` to `const double speed = 0.;`
and rebuild the library. Run the same scalar executable and profile
checker from an empty output directory.

~~~sh
OMP_NUM_THREADS=1 taskset -c 0-11 "$BUILD/octotiger" --hpx:threads=4 --hpx:bind=none \
  --config_file="$SOURCE/test_problems/marshak/marshak.ini"
"$BUILD/test_problems/marshak/marshak_profile_test" "$OLD_PROFILE" final.silo.data/0.silo
~~~

Disabling the face correction alone recovered the original profile
byte for byte. With the correction enabled, the relative L1 changes
were 0.07486% for er and 0.08568% for fx. All transverse copies
of each new profile value agreed exactly. We saved the 32 rows with
17 significant digits. The rerun
passed both the new profile and the unchanged external SILO comparison.
This is a regression reference for the discrete update. The independent
diffusion checks at cell depth 10,000 still give ratios to c/(3χ)
of 0.999268 on the slope, 0.999709 at a center maximum and 0.999861 at
a face maximum. These smooth profiles do not measure the accuracy of
the steep front.

## Removal of optional integrators and reconstructions

Radiation uses van Leer PLM and PD-ARS. For two substeps starting at
0.05 with length 0.05 the [boundary test](boundary.cpp) samples at
0.05, 0.10, 0.10 and 0.15. The two midpoint samples belonged to the
retired three-stage split update. The [transport test](transport.cpp)
checks the production PLM face flux directly. The [restart test](fields.cmake)
compares two sets of five adaptive steps with ten uninterrupted steps,
including the substep counts and all four radiation fields.

The profile and its tolerance are unchanged. On MrCharlie, the level-2
run before removal of the optional solvers and the run after removal
agreed exactly in all four profile fields at all 32,768 cells. Both
passed the same profile and external SILO checks shown below.
The split solver commands later in this file apply only to the
historical revisions that supported them.

## Van Leer PLM regression

Revision `84535098a` replaces the PPM traces and nine quadrature points
with one pair of linear van Leer traces at each face center. At the cell
depth of 6.25 the isotropic pressure also tends toward the arithmetic
average of neighboring pressures on resolved faces. Both changes affect
the discrete front and the timestep sequence. The new `profile.dat`
records the result at t = 1. The previous PPM profile remains available
in `fa00d7bc7`.

On MrCharlie both revisions ran the same scalar test with four workers,
GCC 13, Release, C++20, native architecture, FP contraction off, 8³
interiors and 15 fields. The following commands use the same
`marshak.ini` and compare the same zones with the same criterion
`|new − ref| > 1e−12 (1 + |new| + |ref|)`. Run them on each solver
revision with its own build directory and again with the new reference.

~~~sh
cmake --build "$BUILD" --target radiation_tests
ctest --test-dir "$BUILD" --output-on-failure -R '^test_problems.cpu.marshak.diff$'
ctest --test-dir "$BUILD" -V -R 'marshak[.]imex$'
~~~

Each entry gives the number of mismatches out of 32,768 and maximum
absolute error against the PPM reference.

| Field | Before | After |
|---|---:|---:|
| egas | 0 / 0 | 12,288 / 0.350369 |
| tau | 0 / 0 | 18,432 / 0.175260 |
| er | 0 / 0 | 12,288 / 0.360067 |
| fx | 0 / 0 | 12,288 / 0.090260 |

The new columns come from the same four leaves described below, with
17 significant digits. All transverse copies agree exactly. Both the
new profile and the unchanged external SILO comparison passed. This
is a discrete regression check. The separate [IMEX test](imex.cpp)
measures diffusivity at depth 10,000 against c/(3χ). It gives 0.999268
on a slope, 0.999709 at a cell-centered maximum and 0.999861 at a
face-centered maximum. The [transport test](transport.cpp) checks the
van Leer traces against a hand-computed streaming face.

## Previous PD-ARS regression

The previous `profile.dat` records the default full-speed [PD-ARS
update](PD-ARS.md) in `bbf0fb855`. An optically thick Marshak cell in
this case has χ_R Δx = 6.25. The split integrator lets pressure gradients
build flux throughout the explicit interval before drag acts. The new
solver applies drag in each stage and reduces the energy jump term on
resolved thick faces. This changes the wave profile and the timestep
sequence. The run now takes 45 hydro steps to t = 1, compared with 50
in the split case. The external SILO file and comparison tolerance are
unchanged.

The previous profile came from `f3b58c77b`. It predates changes in
`c3ba80cdb` and `589c35bb2` to solve for accepted moments directly
and scale convergence by the smaller energy reservoir. The split
executable at `988dfcf2a` (the same solver as the pre-PD-ARS branch
`e3555df1e`) already differed at the 10⁻⁹ level. Repeating with the new
code and `--rad_pd_ars=off` reproduced all four pre-change profiles
exactly. Switching to PD-ARS accounted for the larger change below.

Each cell of the table gives the number of zones exceeding the original
criterion out of 32,768 and the largest absolute difference from the old
`profile.dat`.

| Field | Before | New split control | New default |
|---|---:|---:|---:|
| egas | 6,144 / 4.36e−9 | 6,144 / 4.36e−9 | 15,360 / 0.602 |
| tau | 9,216 / 1.79e−9 | 9,216 / 1.79e−9 | 22,528 / 0.417 |
| er | 6,144 / 3.95e−9 | 6,144 / 3.95e−9 | 15,360 / 0.597 |
| fx | 5,120 / 1.41e−10 | 5,120 / 1.41e−10 | 15,360 / 0.0617 |

The [independent diffusion test](imex.cpp) measures the energy change of
a quadratic LTE profile. At cell optical depth 10,000 the ratio of
measured to physical diffusivity at a flattened maximum changes from
2,459.96 (split) to 1,433.98 (PD-ARS with unmodified HLL) to 1.02775
(PD-ARS with the face correction). On a slope the new ratio is 0.99975.
These checks test the asymptotic behavior independently of the stored
finite-resolution profile.

Use the Release build settings below on MrCharlie. Set `BEFORE` and
`AFTER` to the two build directories and `SRC` to the updated source.
Compare against the same old profile in all three runs. The comparison
program reports a nonzero status for a mismatch.

```sh
git -C "$SRC" show e3555df1e:test_problems/marshak/profile.dat > old.dat
ini="$SRC/test_problems/marshak/marshak.ini"
checker="$AFTER/test_problems/marshak/marshak_profile_test"
mkdir before split imex
(cd before && "$BEFORE/octotiger" --hpx:threads=4 --hpx:bind=none --config_file="$ini")
(cd split && "$AFTER/octotiger" --hpx:threads=4 --hpx:bind=none --config_file="$ini" --rad_pd_ars=off)
(cd imex && "$AFTER/octotiger" --hpx:threads=4 --hpx:bind=none --config_file="$ini")
for run in before split imex; do
    "$checker" old.dat "$run/final.silo.data/0.silo"
done
"$checker" "$SRC/test_problems/marshak/profile.dat" imex/final.silo.data/0.silo
ctest --test-dir "$AFTER" --output-on-failure -R 'marshak[.](imex|diff)$'
```

The new values were read at 17 significant digits in the plane order
given below. All transverse copies agreed exactly, and all zones passed
the updated profile check.

## History of the split regression

### Why the earlier solution changed

In `2cebf568f7e4bb2e0550f72be657adf40de993eb` (PR #534), the first
hydro step ends at 0.2. All 16 radiation substeps use that end time for
all three boundary evaluations. The inflow is changing. For example,
the boundary routine gives Fx = 0.538037877788 at 0.05 and
0.290655217245 at 0.2. Holding it at 0.2 changes the energy that enters
the grid. The initial radiation energy is also 2.78255940220709e−56
because the dual energy exponent is applied twice.

In `f3b58c77bdb1464006bf789d5870ea749f6fa42e`, each SSPRK(3,3) step
samples the boundary at its own start, end and midpoint. The initial
dual energy now recovers the specified thermal and equilibrium radiation
energy of 1e−20. Transport uses the directional M1 characteristic speeds,
and the implicit source accepts a converged trial even when a bracket
endpoint still has a large residual. The boundary, transport and implicit
tests exercise those relations independently. This is a numerical
regression profile for the corrected discretization.

### Earlier comparison against the original reference

Both revisions ran on MrCharlie with GCC 13.3, CPU Release, C++20,
`-march=native`, FP contraction off, 15 fields, and the same `marshak.ini`.
Both reached t = 1. The table shows values in `/100` at cell zero and the
number of differing cells reported against the original file.

| Field | Original | #534 | Corrected | Differences before | Differences after |
|---|---:|---:|---:|---:|---:|
| egas | 2.59625214552218 | 2.59625214552218 | 2.59476330344737 | 0 | 14336 |
| tau | 1.77258929040538 | 1.77258929040538 | 1.77197931692052 | 0 | 19456 |
| er | 2.61586199488993 | 2.61586199488993 | 2.61427984423993 | 0 | 14336 |
| fx | 0.192921936788166 | 0.192921936788167 | 0.191807100913848 | 0 | 13312 |

### Reproducing the earlier split regression

Use a separate source and build directory for each revision. Set
`SRC`, `BUILD`, `RUN`, `TESTDATA` and `BROWSER` to absolute paths, with
the same dependency prefixes in the environment. Run the following
commands for each revision on a host with eight workers available.

```sh
cmake -S "$SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_C_COMPILER=gcc-13 \
  -DCMAKE_CXX_FLAGS=-march=native -DCMAKE_POLICY_DEFAULT_CMP0119=NEW \
  -DOCTOTIGER_WITH_CXX20=ON -DOCTOTIGER_WITH_TESTS=ON \
  -DOCTOTIGER_WITH_GRIDDIM=8 -DOCTOTIGER_WITH_MAX_NUMBER_FIELDS=15 \
  -DOCTOTIGER_WITH_FAST_FP_CONTRACT=OFF -DOCTOTIGER_TESTDATA_DIR="$TESTDATA"
cmake --build "$BUILD" -j4 --target octotiger
mkdir -p "$RUN"
cd "$RUN"
"$BUILD/octotiger" --hpx:threads=8 --hpx:bind=none \
  --config_file="$SRC/test_problems/marshak/marshak.ini"
"$BROWSER" -q -e diff -x 1.0 -R 1.0e-12 \
  -E 'idle_rate,locality,/_hdf5libinfo,/_silolibinfo,lx,ly,lz,wx,wy,wz' \
  "$TESTDATA/marshak.silo" final.silo.data/0.silo > original.diff
grep -oE '[a-z0-9_]+[.]vals' original.diff | sort | uniq -c
```

The profile comes from the corrected run. In x order, read
`vals[0,0:7]` for the four fields on leaves `/100`, `/140`, `/104` and
`/144` with the SILO browser and transpose each group into eight rows.
For example, `"$BROWSER" -q -e '/100/er.vals[0,0:7]' final.silo.data/0.silo`
returns the first eight radiation energies.

With the reference change applied, build the test executables and run
the complete comparison. CTest schedules the simulation and profile
check as prerequisites of the SILO diff.

```sh
cmake --build "$BUILD" -j4 --target radiation_tests
ctest --test-dir "$BUILD" --output-on-failure -R '^test_problems.cpu.marshak.diff$'
```

The profile check rejects the old snapshot at `/100/egas[0]`. The
corrected run passes the profile check and the remaining SILO comparison
with zero reported differences.

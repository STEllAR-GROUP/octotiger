# Marshak wave regression at t = 1

`profile.dat` holds the four evolving fields of the level-2, 8³-cell block
test. Each row gives `egas tau er fx` at one x cell center, ordered from
x = −0.96875 to +0.96875 with spacing 0.0625. The inflow is planar.
`profile.cpp` compares all 32,768 zones, including every transverse copy,
with the same relative difference criterion as the SILO browser. The
unchanged external file `octotiger-testdata/marshak.silo` still supplies
the other fields and mesh. Its SHA-256 is
`44ea1b592dccc4805f938f84fd43cf39d20d4152b994e7e9cb991396463eaa1f`.

## Why the solution changes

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

## Comparison against the original reference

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

## Reproduction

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

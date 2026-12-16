# Grid-8 stellar references for the combined fixes

The December 15 combined build included the outflow correction and the
white-dwarf (WD) energy floor. Its [#526 references](https://github.com/STEllAR-GROUP/octotiger/pull/526)
still allowed the previous boundary inflow. On MrCharlie, **62 of 74**
stellar checks passed against those data. **All 74 passed** with the
updated expectations and data `867683428`. The comparisons retain the
original precision, the 192 internal IPR faces and the grid-16 expectations.

## Why the results changed

Clipping the velocity in a ghost cell still lets the Riemann solve draw
mass into the grid. Commit `09daf86fb` blocks the inward numerical flux
at physical outflow faces while retaining normal stress and its work.
Reversing just that change restored the old norms, the old step-11 face
and the previous rotating-star and IPR cell values bit for bit. It also
made `grid.outflow` measure inward advection of −0.209442 instead of zero.

| Grid-8 check | Before the outflow fix | After the fix |
|---|---:|---:|
| Rotating ideal gas, `tau` L1 | 1.403754e-05 | 1.403770e-05 |
| Rotating ideal gas, `spc_2` L1 / RMS | 7.827316e-13 / 3.102498e-12 | 7.996159e-13 / 3.103830e-12 |
| Rotating WD, `tau` L1 | 6.103896e-04 | 6.103898e-04 |
| Rotating WD, `spc_2` L1 / RMS | 7.157337e-13 / 2.961999e-12 | 7.326184e-13 / 2.963394e-12 |
| IPR step 11, `ul` | 1.705184e-02 | 1.631183e-02 |
| IPR step 11, `vl` | 6.542483e-02 | 4.069777e-02 |

Summing the signed species outflows identified 128 of 288 leaves with net inflow
in each rotating case, 56 of 176 in IPR and 248 of 848 in the cold WD.
After the fix each count was zero. In IPR the diagnostic moved from an
x face at (0.78125, −0.78125, −0.78125) to a z face at
(−0.78125, −0.78125, 2.34375). The printed time, step size, wave speed
and right state stayed the same.

| SILO file | Old field differences at the test tolerance | Reason to replace |
|---|---:|---|
| `rotating_star_without_am.silo` | 0 at 1e-12 | The file recorded inward flow in the atmosphere. The cell comparison alone missed this. Regenerated from the corrected legacy run. |
| `star_with_eos_ipr.silo` | 190,184 at 1e-11 | The changed flux also affects the final state. All 901,120 field values, mesh coordinates and time matched the [#535 snapshot](https://github.com/dmarce1/octotiger-testdata/commit/7f674e3841113ba23a750c5c66f2adf651b8785c), which is reused unchanged. |
| `wd_equilibrium_1msun_grid8.silo` | 3,451,010 at 1e-12 | The previous cold atmosphere used different boundary and energy-floor treatments. Regenerated after the controls below. |

Difference counts use SILO browser output rows containing `.vals` or a
missing object. The independent bitwise comparisons read finite field
values by leaf ID and check mesh coordinates. File hashes, commands and
measurements are in the [rotating and IPR](../octotiger-testdata/stellar_outflow_provenance.json)
and [cold WD](../octotiger-testdata/wd_equilibrium_provenance.json) records.

## Cold WD controls

The equilibrium comparison still failed when outflow alone was reversed.
Commit `9c8d356bf` also bounds gas energy after raising density and
damping momentum. It includes cold energy at the new density, the thermal
floor and remaining kinetic energy. Removing it made `grid.wd_floor`
return 8.14325e-18 where the lower bound was 5.17064e-17.

| Matched combined solver on MrCharlie | Block 100, `egas[0]` | Field differences vs #526 at 1e-12 |
|---|---:|---:|
| Both corrections reversed | 16132363876.5984 | 2,010,115 |
| Only outflow reversed | 16132364516.3671 | 3,359,269 |
| Both corrections enabled | 28003662887.9646 | 3,452,995 |
| Both enabled with reproducible CPU math | 28003662887.9646 | 3,451,010 |

The first three rows use the same combined source and native glibc 2.39.
They retain the other combined changes, including the AMR ghost limiter.
The last row uses the scalar WD `asinh` and `pow` fixes from
`a8e6331f7` and `6cc35c54c`. Those changes isolate library rounding
from the boundary effects. All 4,341,760 final field values matched
both the archived glibc 2.43 combined run and an independent repeat
with the new build. The old #526 sample was 16132363876.6073.

All ten independent physics checks passed. After three steps the relative
mass drift was 1.96e-12, relative L1 density drift was 6.97e-4 and RMS
speed divided by dynamical speed was 1.15e-3. The [physical check](wd_equilibrium/README.md)
still records 24,688 cells with negative conserved gas energy. They hold
1.90e-5 of the mass. The dual-energy pressure check passed. This short
regression leaves long-term atmospheric stability open.

## December 15 Queen Bee 4 failures

These are the original full-suite results, including repetitions across
backends. The last two columns count failed checks.

| Build and Slurm job | Passed / run | Rotating norms + IPR | Cold WD |
|---|---:|---:|---:|
| CPU with HPX TCP 1265249 | 244 / 256 | 8 + 3 | 1 |
| Kokkos CPU 1265529 | 353 / 366 | 9 + 3 | 1 |
| Native CUDA 1265281 | 359 / 375 | 13 + 3 | 0 |
| CUDA and Kokkos CUDA 1265253 | 588 / 619 | 28 + 3 | 0 |

The native CUDA and Kokkos CPU runs already used the revised WD `tau`
expectation. Accelerator builds omit the cold WD application comparison.
The CPU and A100 controls (1265254 and 1265343) restored 11 and 31
stellar checks respectively by reverting outflow, and both broke
`grid.outflow`. All 66 failed log checks match the new expressions
when replayed against the saved JUnit output. The other six failures were
four IPR and two cold WD file comparisons. The new simulations and full
file comparisons ran on MrCharlie. The cluster totals remain historical.

## Reproduce the controls and the reference checks

Use the source checkout containing this note and the matching test-data
checkout. `b2a983328` restores the combined tree `d8fdee0c7`.
`e6c93b2f2` adds the two existing WD math fixes with all expectations
unchanged. Use GCC 13.3, HPX 2.0 with TCP, Vc, shared Silo 4.12.1 and
NumPy. Supply dependency prefixes for the local installation. Use the
same browser field exclusions in all variants, including the older test
definitions. The loop below applies the current stellar field
selection to older CTest definitions before running them.

```bash
set -eu
export CC=gcc-13 CXX=g++-13 HPX_NUM_WORKER_THREADS=4 HPX_USE_GUARD_PAGES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
src=$PWD
tmp=$(mktemp -d)
mkdir "$tmp/old"
git -C octotiger-testdata archive a5ba1b693 | tar -x -C "$tmp/old"
for variant in neither no_outflow combined portable updated; do
    tree=$tmp/$variant
    build=$tmp/build-$variant
    mkdir "$tree"
    rev=b2a983328
    data=$tmp/old
    case "$variant" in
        portable) rev=e6c93b2f2 ;;
        updated) rev=HEAD; data=$src/octotiger-testdata ;;
    esac
    git archive "$rev" | tar -x -C "$tree"
    case "$variant" in
        neither|no_outflow)
            git diff 09daf86fb^ 09daf86fb -- src/grid.cpp | (cd "$tree" && git apply -R) ;;
    esac
    if [ "$variant" = neither ]; then
        git diff 9c8d356bf^ 9c8d356bf -- src/grid.cpp | (cd "$tree" && git apply -R)
    fi
    cmake -S "$tree" -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-march=native \
        -DCMAKE_POLICY_DEFAULT_CMP0119=NEW -DOCTOTIGER_WITH_CXX20=ON -DOCTOTIGER_WITH_Vc=ON \
        -DOCTOTIGER_WITH_TESTS=ON -DOCTOTIGER_WITH_GRIDDIM=8 -DOCTOTIGER_WITH_RADIATION=ON \
        -DOCTOTIGER_WITH_MAX_NUMBER_FIELDS=15 -DOCTOTIGER_WITH_FAST_FP_CONTRACT=OFF \
        -DOCTOTIGER_TESTDATA_DIR="$data"
    cmake --build "$build" --parallel 4 --target octotiger gen_rotating_star_init \
        wd_equilibrium_model_test grid_state_test wdeos_sound_speed_test
    if [ "$variant" != updated ]; then
        fields=$(sed -n '/^set(stellar_diff_exclusions/{n;s/.*"\(.*\)".*/\1/p;}' "$src/test_problems/CMakeLists.txt")
        test -n "$fields"
        for case_name in rotating_star star wd_equilibrium; do
            sed -i "s|\"-E\" \"[^\"]*\"|\"-E\" \"$fields\"|g" \
                "$build/test_problems/$case_name/CTestTestfile.cmake"
        done
    fi
    rc=0
    ctest --test-dir "$build" -j1 --no-tests=error --output-junit "$tmp/$variant.xml" \
        -R 'rotating_star|star[.]eos_ipr|wd_equilibrium|^grid[.]|^wdeos' || rc=$?
    if [ "$variant" = updated ]; then test "$rc" = 0; else test "$rc" = 8; fi
done
```

The local comparisons ran independent scenarios in separate directories.
Counting each fixture once gives 74 distinct stellar tests plus nine grid
checks and one WD EOS check. All 84 passed with the new references.
For the original combined run, the 12 failures among the 74 stellar
checks matched the CPU job above. The unchanged `grid.outflow` and
`grid.wd_floor` tests passed with both corrections enabled.

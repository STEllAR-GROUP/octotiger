# Coarse-fine face count in the IPR Star test

At step 11 each of the two nested refinement regions has six sides
with four by four fine faces per side. The mesh has 192 coarse-fine
faces. The previous diagnostic included 120 exterior faces on levels
one and two, adding `6 × (2² + 4²)` to the count. Commit `c5ae18f79`
counts four faces per coarse leaf adjacent to a refined neighbor.
The Star check in `test_problems/star/CMakeLists.txt` now tests that
count specifically at step 11.

| Build | Faces | Original check for 312 | Step 11 check for 192 |
| --- | ---: | --- | --- |
| Release base `ddbf5507e` | 312 | Pass | Fail |
| Before `c3210ed88` | 312 | Pass | Fail |
| After `c5ae18f79` | 192 | Fail | Pass |

All three runs had 201 grids, 176 leaves, `t = 7.386711e+00` and
`dt = 6.749855e-01` at step 11. Their final supported fields agreed
with each other at the Star tolerance of `1e-11`. The same fields
differed identically from the pinned `edc3af84e` Star snapshot in all
three runs. The published `a5ba1b693` snapshot from PR #526 matched all
three. The face-count change in `21acee010` left numerical assertions,
SILO references and tolerances untouched. The subsequent
[grid-8 stellar update](stellar_references.md) documents the matched
flux controls and the change in numerical expectations.

## Reproduction

Use GCC 13, Release, C++20, Vc, `-march=native`, grid dimension 8,
radiation and tests enabled. Set the build variables below to absolute
paths for the three revisions above. From the source root run

```sh
config="$PWD/test_problems/star/star.ini"
runs=$(mktemp -d)
for build in "$BASE_BUILD" "$BEFORE_BUILD" "$AFTER_BUILD"; do
  (
    cd "$(mktemp -d "$runs/star.XXXXXX")" || exit 1
    "$build/octotiger" --hpx:threads=4 --hpx:bind=none \
      --config_file="$config" --disable_diagnostics=on \
      --monopole_host_kernel_type=LEGACY --multipole_host_kernel_type=LEGACY \
      --monopole_device_kernel_type=OFF --multipole_device_kernel_type=OFF \
      --hydro_device_kernel_type=OFF --hydro_host_kernel_type=LEGACY \
      --amr_boundary_kernel_type=AMR_LEGACY > run.log 2>&1 || exit 1
    grep '^TS 11::' run.log
    grep -q 'amr_boundaries: 312' run.log && echo "Original check passed" || echo "Original check failed"
  ) || exit 1
done
```

To check both CTest definitions on the same output, set `UPDATED_BUILD`
to a build with the new assertion. Run the log check by itself from
each saved run directory, leaving solver and cleanup fixtures disabled.

```sh
for run in "$runs"/star.*; do
  cp "$run/run.log" "$run/star_eos_ipr_legacy.txt"
  for build in "$BEFORE_BUILD" "$UPDATED_BUILD"; do
    cp "$build/test_problems/star/CTestTestfile.cmake" "$run/"
    ctest --test-dir "$run" --no-tests=error -FA '.*' \
      -R '^test_problems[.]cpu[.]star[.]eos_ipr[.]legacy[.]TS11_boundaries_regex$'
  done
done
```

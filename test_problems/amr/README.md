# Counting AMR faces in the IPR star test

At step 11 the star has two nested regions of refinement. Each has
`6 × 4 × 4 = 96` fine block faces touching coarser blocks. Counting those
neighbors in either output mesh gives 96 faces at level 3 and 96 at level 4.

The original `test_problems/star/CMakeLists.txt` expected 312. The old
counter also counted missing neighbors at the physical boundary on
levels 1 and 2, adding `6 × (2² + 4²) = 120` faces. In `aee9b30a4`,
`node_server::count_amr_faces` counts four fine faces for each coarse
leaf face next to a refined neighbor. The step 11 check in `f4cec48d3`
therefore expects 192.

## Reproducing the change

Use CPU Release builds of the two revisions with GCC 13, `-march=native`,
Vc, `INX=8` and tests enabled. Set `BASE_BUILD` and `FIXED_BUILD` to their
absolute build paths in table order. Run from the source root with the
same `star.ini` for both builds.

```sh
config="$PWD/test_problems/star/star.ini"
runs=$(mktemp -d)
for build in "$BASE_BUILD" "$FIXED_BUILD"; do
    (
        cd "$(mktemp -d "$runs/run.XXXXXX")" || exit 1
        "$build/octotiger" --hpx:threads=4 --hpx:bind=none \
            --config_file="$config" --disable_diagnostics=on \
            --monopole_host_kernel_type=LEGACY --multipole_host_kernel_type=LEGACY \
            --monopole_device_kernel_type=OFF --multipole_device_kernel_type=OFF \
            --hydro_host_kernel_type=LEGACY --hydro_device_kernel_type=OFF \
            --amr_boundary_kernel_type=AMR_LEGACY > run.log 2>&1 || exit 1
        grep '^TS 11::' run.log
    ) || exit 1
done
ctest --test-dir "$FIXED_BUILD" --output-on-failure --no-tests=error \
    -R '^test_problems\.cpu\.star\.eos_ipr\.legacy\.TS11_boundaries_regex$'
```

| Revision | Step 11 faces | Original check (312) | Updated check (192) |
| --- | ---: | --- | --- |
| `ddbf5507e` | 312 | Pass | Fail |
| `f4cec48d3` | 192 | Fail | Pass |

Both runs reported 201 grids, 176 leaves, `t = 7.386711e+00` and
`dt = 6.749855e-01`. The final snapshots agreed at the star test's
relative tolerance of `1e-11` for the supported fields. The updated
CTest boundary check passed. No SILO reference changed.

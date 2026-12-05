This regression test writes and reopens real SILO files through the native
SILO C API; it needs no stored reference data. Configure Octo-Tiger with
`OCTOTIGER_WITH_TESTS=ON`, build `octotiger` and `silo_ghosts_check`, then run:

```sh
ctest --test-dir <build> -R '^test_problems.cpu.silo_ghosts$' --output-on-failure -j1
```

The runner uses six sequential, two-thread LEGACY CPU SOD runs with eight
level-one blocks and an oblique diaphragm. Each run has a 120-second timeout.
Nondefault mesh scale and length conversion exercise physical output coordinates
and hydro unit conversion, including after restart.
Files and logs remain under the build directory's
`test_problems/silo_ghosts/runs` for inspection.

The cases cover the default disabled option, enablement from a configuration
file and from the command line, combined legacy offsets `(1,-2,3)`, and a
continuing restart from a file containing diagnostic meshes. The inspector
resolves every multimesh/multivar external reference and checks native ghost
offsets, dimensions, coordinates, all 26 direction regions and their cell
counts, the ghost mask, refinement level, and the documented snapshot policy.
It compares every normal hydro field between paired runs, compares owned cells
with diagnostic interior cells, verifies the old offset sampling against the
full diagnostic arrays, and confirms offsets leave diagnostic data unchanged.
One restart input carries three extra hydro fields and per-block outflows from
the old file layout. The test checks the exact post-restart inventory and compares
every surviving field and outflow against the restart from ordinary output.

This validates the files and restart behavior; it does not exercise VisIt's UI
or certify halo freshness. The diagnostic mesh deliberately contains the halo
values stored at the output request.

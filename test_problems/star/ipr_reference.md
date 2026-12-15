# IPR star at step 11

The LEGACY [IPR star test](CMakeLists.txt) checks the state sampled on
the face that limits the timestep. The [flux kernel](../../octotiger/unitiger/hydro_impl/flux.hpp)
records a reconstructed state in `ts.ul`. The [step log](../../src/node_server_actions_3.cpp)
prints its density as `ul` and its momentum magnitude divided by density
as `vl`. A change in the selected face can change both values even when
the printed timestep and maximum wave speed stay the same.

## Why the references changed

Two flux corrections separate the original reference from the new one.

1. [PR #521](https://github.com/STEllAR-GROUP/octotiger/pull/521)
   (`9819b2862`) computes the gravitational energy flux from the mass
   flux and a shared face potential. This removes potential energy
   transport at zero mass flux and changes the gas energy update.
2. `09daf86fb` enforces `inflow_bc=false` on the computed physical face
   flux. Clipping the ghost velocity alone still let the Riemann solver
   transport mass inward. The corrected flux affects subsequent states
   and which face limits the timestep.

All runs used [star.ini](star.ini) and started with identical values for
the ten fields checked by the SILO test. We used the same Silo browser
settings (`-x 1.0 -R 1.0e-11`) for all comparisons. Of the three reference sets,
only the one in the last column passed both TS11 checks and the
`star_with_eos_ipr.silo` comparison in each row.

| Solver | `ul` | `vl` | Leaves with net inflow | Passing reference |
| --- | --- | --- | --- | --- |
| `e05b73816` with pre-#521 flux | `1.680619e-02` | `6.075094e-02` | 56 of 176 | Original (`edc3af84` data) |
| `e05b73816` | `1.705184e-02` | `6.542483e-02` | 56 of 176 | [#526](https://github.com/STEllAR-GROUP/octotiger/pull/526) (`a5ba1b69` data) |
| `09daf86fb` and `503cb23fa` | `1.631183e-02` | `4.069777e-02` | 0 of 176 | Updated |

Between `e05b73816` and `09daf86fb` the sum of final leaf
`rho_1_outflow` changed from `-2.789729e-11` to zero. Both runs printed
`dt = 6.749855e-01` and `a = 9.259458e-01`. The reported cell changed
from `(0.78125, -0.78125, -0.78125)`, dimension 0, to
`(-0.78125, -0.78125, 2.34375)`, dimension 2. The snapshot also changed.
For example, the SILO comparison against #526 reported 38,960 differences
in gas energy. The ten final fields matched bit for bit between
`09daf86fb` and `503cb23fa`.

An independent CPU Release run passed `TS11_ul_regex`, `TS11_vl_regex`
and `diff` with the updated references. All ten final fields matched the
new snapshot bit for bit. The simulation and cleanup also passed (5/5).

## Reproduction

For the first row, use a disposable checkout of `e05b73816` and restore
only the two hydro flux headers from `de83c674b`, the first parent of #521.

```sh
git diff 9819b2862 de83c674b -- octotiger/unitiger/hydro_impl | git apply
```

Run the following from the source root for that control, clean checkouts
of the listed revisions with their original references, and the updated
checkout. The matched runs used GCC 13.3, HPX 2.0, glibc 2.43, one
locality and three HPX workers. The intermediate references are from
`6b1f5179f` in #526.

```sh
git submodule update --init octotiger-testdata
build=$(mktemp -d)
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-march=native \
  -DOCTOTIGER_WITH_CXX20=ON -DOCTOTIGER_WITH_TESTS=ON \
  -DOCTOTIGER_WITH_GRIDDIM=8 -DOCTOTIGER_WITH_FAST_FP_CONTRACT=OFF \
  -DOCTOTIGER_TESTDATA_DIR="$PWD/octotiger-testdata"
cmake --build "$build" --target octotiger -j2
export HPX_NUM_WORKER_THREADS=3 OMP_NUM_THREADS=1
ctest --test-dir "$build" -j1 --no-tests=error \
  -R '^test_problems\.cpu\.star\.eos_ipr\.legacy\.(TS11_(ul|vl)_regex|diff)$'
```

To retain the outputs, add `-FC '.*'` to CTest. This keeps
`star_eos_ipr_legacy.txt` and
`final.silo.data/0.silo` under `$build/test_problems/star`. The reference
is the unmodified data file from the `503cb23fa` run. The input,
command and file hashes are recorded in
[the test-data provenance file](../../octotiger-testdata/ipr_star_reference_provenance.json).

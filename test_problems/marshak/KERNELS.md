# M1 radiation kernels

Select the backend at launch with `--rad_kernel=scalar` (default),
`--rad_kernel=simd` or `--rad_kernel=cuda`. The same switch covers
reconstruction, face fluxes and implicit matter exchange. Timestep selection,
AMR boundary exchange, refluxing, [PD-ARS](PD-ARS.md) stage weights and
the checkpoint format are shared. The backend can change on restart.

## Build

Use `-DOCTOTIGER_WITH_RADIATION=ON` and the CPU architecture flags appropriate
for the compute nodes. The SIMD path uses the project's host SIMD type.
On a scalar build it can only use one lane. To add the standalone CUDA
kernels, set `-DOCTOTIGER_WITH_RADIATION_CUDA=ON` and specify the target
architecture, for example `-DCMAKE_CUDA_ARCHITECTURES=80` on the A100.
Use a CUDA toolkit with a supported host compiler. This path works with
CPU-only HPX, gravity and hydro builds. For numerical comparisons, set
`-DOCTOTIGER_WITH_FAST_FP_CONTRACT=OFF`.

## HLL wave speeds

At each face center, evaluate the extreme eigenvalues
of the M1 flux Jacobian separately for the left and right traces.
Let `f = F/(cE)`, `fn = f · n` for the face normal n, and `vg` be the
normal velocity of the rotating grid at that point. The [scalar and SIMD kernels](../../src/radiation/transport_simd.cpp)
and [CUDA kernel](../../src/radiation/cuda_kernel.cu) use

```
s      = sqrt(4 - 3 min(f · f, 1))
spread = sqrt(max(0, (2/3) (s - 1) (s - 3 fn²/(2+s))))
λ±     = (c/s) (fn ± spread) - vg
a−     = min(0, λ−(left), λ−(right))
a+     = max(0, λ+(left), λ+(right))
```

With a stationary grid the eigenvalues are ±c/√3 at zero flux and
coalesce at c fn for a streaming beam. In a zero-width fan, for instance
a tangential beam on a stationary face, the solver averages the two
physical fluxes. Optical depth modifies the energy jump dissipation
described in [PD-ARS](PD-ARS.md) and leaves the wave speeds unchanged.

## Implementation

* Reconstruct E and each component of F/E along the face normal. For
  adjacent differences a and b with the same nonzero sign, add or subtract
  the van Leer half-slope a b / (a + b). Otherwise use the cell value.
  Bound the vector magnitude by c before recovering F. Use one HLL
  solve per face and divide each flux component separately. A shared
  reciprocal changed rounding enough to perturb the DWD atmosphere
  in a 100-step regression run.
* Each face needs four cells, so radiation exchanges two ghost layers.
  Fine ghost interpolation remains slope-limited linear with a common
  realizability correction. New child interiors use piecewise constant
  injection. Each parent value travels once and fills eight fine cells.
* CPU sweeps reuse the right trace for the next face. SIMD lanes span
  adjacent z cells for x and y sweeps and adjacent y rows for the z sweep.
  The scalar path uses the same code with one lane. A rolling stencil
  avoids block-sized scratch arrays for F/E. Only two one-dimensional
  coordinate arrays are needed for grid rotation. Each sweep also reuses
  the centered M1 flux for the next [face check](PD-ARS.md#conservative-face-correction).
* The flux array for each axis has one extra plane in the normal
  direction. For an 8³ block it holds 576 faces per axis. The twelve
  compact arrays total 54 KiB. All three backends write the same order.
  Covered blocks without a flux correction exchange only boundary
  data and restricted states. Their interiors are replaced at every stage.
* CUDA assigns one thread to each face and launches all three axes together.
  Both kernels reuse nonblocking streams, device allocations and pinned
  host buffers. Use one HPX locality per GPU.
  Bind its workers to GPU-local cores and restrict CUDA visibility to
  that GPU before the process starts. The standalone backend is independent
  of HPX GPU executor settings.
* Set `--max_kernels_fused=8` to aggregate up to eight ready blocks per
  locality for both transport and the implicit source solve. The default
  of one launches immediately on the calling worker. With aggregation
  enabled, each queue has two independent streams and retains at most
  two batch buffers. The source solver has one queue and each transport
  depth layout has its own. Additional callers suspend on HPX futures.
  Each driver picks up queued blocks as soon as its preceding writeback
  finishes. It never waits to fill a batch. This follows the eager
  approach of [Daiß et al. (2022)](https://arxiv.org/pdf/2210.06438#page=6)
  while retaining support for a CPU-only HPX build.
* With variable extinction and 8³ interiors, transport copies 48,272 bytes
  in and 55,296 out per block. The input includes two face layers of
  moments, one of optical depth and 18 geometry and speed values. Uniform
  extinction saves 7,160 bytes. The batch uses one upload, one launch
  and one download for all participating blocks.
* Scalar, SIMD and CUDA freeze opacity at stage entry and solve the same
  [mixed-frame residual](PD-ARS.md#mixed-frame-coupling-through-second-order-in-vc).
  SIMD records a separate accepted root for each lane. CUDA uses one
  thread per interior cell.
  The host supplies the thermal energy, composition and opacities, and
  updates gas and radiation together after the solve. The source packet
  transfers 53,248 bytes in and 20,480 out per 8³ block. HPX workers
  reuse their block's face-flux storage after reflux and advance to
  prepare the source inputs. At 8³, all 6,656 doubles fit in the 6,912
  doubles already allocated for face fluxes. A driver gathers the ready
  packets into one pinned buffer for one upload and one kernel launch.
  One download replaces just the first five fields, preserving the old
  thermal energy and density scale for writeback by each submitting
  worker. Each block keeps its own timestep, tracer choice and PD-ARS
  stage. Standalone solves with no preceding transport use the direct
  single-block path. The host retries the scalar solver for failed
  brackets, unconverged fluxes, invalid roots, acausal solutions and
  cells needing more than 96 energy iterations. The [DWD notes](../dwd_m1/README.md)
  discuss the grey opacity model and atmosphere limitations.

## Reproduce the comparison

With the test data and tests enabled, use a Release build and run

```bash
cmake --build build --target radiation_tests
ctest --test-dir build --output-on-failure -R 'radiation\.(simd|cuda)\.'
exe=build/test_problems/marshak/marshak_kernels_test
"$exe" --hpx:threads=1 --hpx:bind=none simd 40
"$exe" --hpx:threads=1 --hpx:bind=none cuda 40
```

Run the CUDA commands on one visible GPU per process. The CUDA test also
checks full and partial transport batches with distinct coordinates and
rotation rates. For the source it compares batched outputs against
single-block solves and checks that shrinking the batch preserves the
inputs needed for writeback. Tests compare every active face
including the outer interfaces in all three directions. They also compare
gas and radiation after each implicit stage, mixing equilibrium cells
with cold absorption and a zero-duration streaming beam. The IMEX test
measures diffusion, advection and time accuracy for each enabled backend.

The optional iteration count selects a benchmark. Each result is the median
of five batches after warm-up. Transport includes PLM and HLL for a rotating
block with variable extinction. Source timings include restoring identical
inputs. CUDA timings include packing, transfers, execution, synchronization
and host writeback. These single-worker timings measure individual operations.
For whole-system performance, use the same DWD checkpoint, worker placement
and step count and compare the solver's total time.

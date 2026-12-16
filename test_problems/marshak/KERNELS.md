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

At each of the nine points on a face, evaluate the extreme eigenvalues
of the M1 flux Jacobian separately for the left and right traces.
Let `f = F/(cE)`, `fn = f · n` for the face normal n, and `vg` be the
normal velocity of the rotating grid at that point. The [scalar
implementation](../../octotiger/unitiger/radiation/radiation_physics_impl.hpp)
and both accelerated paths use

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

* Both accelerated paths reconstruct energy and the three flux-to-energy
  ratios with the scalar PPM limiter, enforce the flux bound and apply M1 HLL
  at nine points per face. They fuse reconstruction with transport to avoid
  storing a full set of 27 directional states. The normal radiation pressure
  and optical-depth correction follow the scalar equations. Divide each HLL flux component separately.
  A shared reciprocal changed rounding enough to perturb the DWD atmosphere
  in a 100-step regression run.
* SIMD packs contiguous z indices. It reuses parabolic endpoints on x and y
  faces through one face buffer. For the extra z face it packs adjacent
  y rows and handles incomplete vectors with scalar lanes. With 8³ interiors,
  the three ratio fields need 65,856 bytes of worker-local scratch. A carried
  face takes 2,304 bytes with eight double lanes.
* CUDA integrates a tile of 32 faces with one warp per quadrature point and
  reduces in the scalar order. Each host worker reuses one nonblocking stream,
  one device allocation and one pinned host buffer for both kernels.
  Workers take turns choosing among visible devices on first use.
  Use `CUDA_VISIBLE_DEVICES` to restrict this set. The standalone backend
  manages its own streams independently of the HPX GPU executor settings
  `number_gpus` and `executors_per_gpu`. Each transfer pair finishes
  before the caller uses the output. Kernels across workers can overlap.
  With variable extinction and 8³ interiors, transport copies 94,976 bytes
  in and 55,296 out per block plus launch arguments. It sends the interior
  and six planes of optical depth. Uniform extinction saves 7,168 bytes.
* Both source paths freeze the opacity at stage entry and solve the same
  normalized energy residual. The SIMD implementation records a separate
  accepted root for each lane. CUDA uses one thread per interior cell.
  The host supplies the thermal energy, composition and opacities, and
  updates gas and radiation together after the solve. The source packet
  transfers 53,248 bytes in and 24,576 out for 8³ cells. Failed brackets,
  invalid roots and cells needing more than 96 bisections retry the scalar
  solver. The numerical recoil and atmosphere caveats in the
  [DWD notes](../dwd_m1/README.md) still apply.

## Reproduce the comparison

With the test data and tests enabled, use a Release build and run

```bash
cmake --build build --target radiation_tests
ctest --test-dir build --output-on-failure -R 'radiation\.(simd|cuda)\.'
exe=build/test_problems/marshak/marshak_kernels_test
"$exe" --hpx:threads=1 --hpx:bind=none simd 40
"$exe" --hpx:threads=1 --hpx:bind=none cuda 40
```

The CUDA commands require a visible GPU. Tests compare every active face
including the outer interfaces in all three directions. They also compare
gas and radiation after each implicit stage, mixing equilibrium cells
with cold absorption and super-streaming recoil cases. The IMEX test
measures diffusion, advection and time accuracy for each enabled backend.

The optional iteration count selects a benchmark. Each result is the median
of five batches after warm-up. Transport includes PPM and HLL for a rotating
block with variable extinction. Source timings include restoring identical
inputs. CUDA timings include packing, transfers, execution, synchronization
and host writeback. These single-worker timings measure individual operations.
For whole-system performance, use the same DWD checkpoint, worker placement
and step count and compare the solver's total time.

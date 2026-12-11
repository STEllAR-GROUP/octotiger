# Multigrid gravity

This MPI solver computes the cell-centered potential satisfying
∇²φ = 4πGρ. The default second-order Laplacian uses the six face neighbors and the center,
with coefficients `(1, 1, 1, 1, 1, 1, -6) / dx²`. The solver computes
acceleration as the negative potential gradient at each face and returns its
cell-centered average. Select `--multigrid_order=4` for fourth-order point
potential and acceleration with a conservative face-integrated Poisson operator.

The MPI octree V-cycle uses two red–black sweeps on descent and four on
ascent. After presmoothing, the coarse grid receives four times the octet
average of the remaining normalized residual. The factor of four accounts
for the change in squared cell width. Each coarse correction starts at zero.
On ascent, the child adds the trilinearly interpolated parent correction
before postsmoothing. The correction and potential use the same quadratic
coarse–fine ghost interpolation and area-averaged normal flux.
[Original source at the imported revision](https://github.com/dmarce1/AstroHydro_AMR_MPI/tree/447b14372420db73de652e1c8f8d564c0885f3e0/src/multigrid)
· [Gravity residual-correction algorithm](https://github.com/STEllAR-GROUP/octotiger/commit/3a0e7a06441e75136d6a783f7bda5450d05f0943)

### Fourth-order discretization

The source is the mass in each cell divided by its volume. The unknown is the
potential at the cell center. A four-point normal derivative gives the field
at each face center. A transverse second-derivative correction integrates
that field over the square face to fourth order. The Poisson operator takes
the divergence of these fluxes, using the sum of the four fine-face integrals
at a coarse–fine interface. Hydro receives the fourth-order centered negative
gradient at each cell center.

Two ghost layers supply the normal stencil. At isolated boundaries, a
three-point Gauss rule in each coordinate averages the exterior multipole
potential over each required ghost cell. For a harmonic potential, cubic
symmetry relates the leading fourth-order averaging error to the mean at
the eight outer quadrature nodes. Reusing those nodes recovers the ghost
center value with sixth-order accuracy. The interior stencil and the
boundary data therefore represent the same point quantity. An explicit
boundary callback supplies point values directly.

The second-order V-cycle computes a correction from the fourth-order
residual. Iteration stops on the volume integral of the absolute residual
of the selected operator. At refinement interfaces the solver interpolates
point values using up to six samples per coordinate from the donor block.
The default eight-cell blocks support the full stencil. Builds with two or
four cells per block edge use lower-degree interpolation at those interfaces.

## Build and run

From the repository root, with CMake, a C++17 compiler and MPI installed, run

```sh
cmake -S src/multigrid_gravity -B build-mg -DCMAKE_BUILD_TYPE=Release
cmake --build build-mg
mpiexec -n 2 ./build-mg/multigrid_gravity_sphere 2
(cd build-mg && ctest --output-on-failure)
```

The example solves for a smooth, compact sphere in vacuum and reports
volume-weighted relative L2 errors against its analytic potential and
acceleration, and an area-weighted relative L2 error for the outward normal
acceleration on the boundary. The argument sets the maximum refinement level. With the default
eight cells per block edge, level 2 gives a uniform 32³ grid.

The sphere uses `G = 1`, `R = 0.6` and density `(1 − r²/R²)²` for `r < R`,
with vacuum outside. Spherical symmetry gives the radial acceleration
`−G M(<r)/r²`, where the enclosed mass is the integral of `4πr²ρ` from
the center. Integrating the acceleration and matching the exterior potential
`−GM/r` at the surface gives the interior reference. With `s = (r/R)²`,

```text
Φ(r) = −4πG R² (1/6 − s/6 + s²/10 − s³/42)
g(r) = −4πG (1/3 − 2s/5 + s²/7) r_vector
M    = 32πR³/105
```

The test samples both analytic fields at the physical cell centers. The
solver independently computes the default isolated multipole boundary from
the gridded density. Each boundary-face integral is compared with `−GM`
times the exact solid angle subtended by that face. The test separately checks
the sum of the numerical fluxes against the deposited mass by Gauss's law.

Compare levels 3 and 4 (64³ and 128³ at the default block size) with

```sh
mpiexec -n 8 ./build-mg/multigrid_gravity_sphere --check-order
mpiexec -n 8 ./build-mg/multigrid_gravity_sphere --check-order --multigrid_order=4
mpiexec -n 8 ./build-mg/multigrid_gravity_sphere --check-order --multigrid_order=4 --smooth
```

The original density and its first derivative join continuously to vacuum.
Its second derivative jumps at the sphere surface. Fourth-order acceleration
then shows roughly order 3.5 in the volume-weighted L2 norm. The separate
`--smooth` control raises the exponent from 2 to 4 at the same radius and
central density. Its first three derivatives join continuously, and its
potential, acceleration and boundary flux all converge at approximately
fourth order. Each profile uses its own analytic enclosed mass and
potential. The fourth-order runs use cell-averaged densities evaluated by
quadrature. The original second-order test retains midpoint density sampling.

For an equilibrium star with a finite surface, use the index-3 Lane–Emden
polytrope. The test sets the radius to 0.6 at the first zero of the regular
solution, with `G = ρ_c = 1`. The density `ρ_c θ³` joins to vacuum cubically.
Both solver orders receive cell-averaged density and use the isolated multipole
boundary. The independent field reference comes from a radial RK4 integration
with cubic Hermite interpolation. With `α = R/ξ₁`, the interior potential is
`−GM/R − 4πGρ_c α²θ` and the radial acceleration is `4πGρ_c αθ′`. Outside
the star the potential is `−GM/r`.

```sh
mpiexec -n 8 ./build-mg/multigrid_gravity_sphere --polytrope=3 --check-order --multigrid_order=2
mpiexec -n 8 ./build-mg/multigrid_gravity_sphere --polytrope=3 --check-order --multigrid_order=4
mpiexec -n 8 ./build-mg/multigrid_gravity_sphere --polytrope=3 --nodal --check-order --multigrid_order=4
./build-mg/multigrid_gravity_polytrope_gradients 2048
```

On these uniform grids, `--nodal` solves Poisson with the same operator on
dual volumes centered on the interior vertices of the box. For N unknowns
per axis the nodal mesh has N+1 intervals, so the first multipole ghost nodes
lie on the physical walls. The density is averaged over the dual volumes.
The measured flux crosses their outer faces, half a spacing inside the walls.
Reported orders use the actual spacing ratio.

The last command applies second-, fourth-, sixth- and eighth-order centered
gradients directly to the radial reference at cell centers and vertices
on identical meshes. It reports
relative acceleration errors in the volume-weighted L2 norm and their
orders under refinement, separately from the Poisson solves. This diagnostic
uses long double and a radial Lane–Emden step of 1/8192 to resolve the
smallest gradient errors. The 3D solves use a radial reference step of 1/1024.

## Solve on the Octo-Tiger tree

### Hanawa–Mullen volume potential

Select `--gravity=hanawa_mullen` to solve for the cell-volume average of
the Newtonian potential using cell-averaged density. This selects fourth
order automatically. In each axis the face-averaged acceleration is
`(φ[i+2] − 15φ[i+1] + 15φ[i] − φ[i−1])/(12h)` at face i+½.
Its negative divergence gives the axial 13-point Poisson operator. Each
axis contributes coefficients `(−1,16,−30,16,−1)/(12h²)`. Covered parents
receive the mean of their eight children. Fine ghost reconstruction integrates
the coarse-cell polynomial over the target volume. Coarse–fine interfaces
use the same area-matched acceleration flux on both sides.
[Hanawa and Mullen, §III](https://arxiv.org/html/2502.18794v1#S3)

At an isolated boundary the exterior multipole is harmonic. Its average over a
cubic ghost cell of width $h$ is

$$
\bar\phi = \phi - \frac{h^4}{2880}
(\partial_x^4 + \partial_y^4 + \partial_z^4)\phi + O(h^6).
$$

The solver folds the derivative correction into the multipole coefficients for
each cell width. For the default source degree 8, this raises the target degree
to 12. On each plane parallel to a boundary face, it builds a common polynomial
numerator, restricts it to each tangent row, and evaluates the resulting
polynomial along the row by Horner's rule. Each rank computes a physical ghost
value once per level and supplies all local copies from one block-width scratch
row. The geometric plan lasts for the lifetime of the mesh solver.
A supplied boundary callback still uses tensor Gauss integration.

Each converged stage publishes a contiguous cube of volume potentials on
each native leaf, including three ghost layers on faces, edges and corners.
`grid::hanawa_potential_index(i,j,k)` uses zero-based interior coordinates
and k-contiguous storage. Bulk iterations exchange only the two axial ghost
planes. The additional halo is exchanged once for the converged stage.

The CPU high-order operator vectorizes contiguous rows. A CUDA-enabled build
accepts `--multigrid_cuda=on`. Its native CUDA operator batches local blocks
on two streams, transfers interiors and axial halos, and reuses device and
pinned storage across stages. Uniform grids return the 13-point Laplacian
in a single kernel. Adaptive grids return face averages for MPI reflux.
Both paths use the host composite multigrid V-cycle for defect correction.
Local MPI ranks rotate through devices visible to CUDA.

```sh
mpiexec -n 4 ./build-mg/multigrid_gravity_sphere --hanawa_mullen --polytrope=3 --check-order
mpiexec -n 2 ./build-mg/multigrid_gravity_hanawa
# In a standalone build configured with -DOCTOTIGER_WITH_CUDA=ON
mpiexec -n 2 ./build-mg/multigrid_gravity_hanawa --cuda
```

#### Comparing the H&M stencil kernels

The standalone benchmark times a full pass over leaf blocks for two operators.
The uniform operator writes one Laplacian per cell. The adaptive operator writes
the three normal acceleration face arrays that feed flux matching. It reports
median and quartile times in microseconds. CUDA full-pass timing includes host
packing, both PCIe transfers, execution and unpacking. The separate CUDA event
measurement repeats kernels on device-resident chunks in a single stream.

| Variant | SIMD implementation | CUDA implementation |
| --- | --- | --- |
| 0 | Original vectorized rows, one pass per face orientation | Original axial halo packing and shared-memory tile at block width 8 |
| 1 | Contiguous SIMD rows, grouping near and far neighbors for the Laplacian and writing faces one slab at a time | Direct cached reads from contiguous x rows with compact axial ghosts |
| 2 | A rolling five-plane window of x vectors | Warp shuffles for x neighbors, with one thread writing a cell's lower faces |
| 3 | Three directional sweeps reusing first differences | Four successive z cells per thread, with a five-value register window |

The three new CUDA kernels share a compact layout with the same transfer
volume as the original. At block width 8 each block uploads 10,248 bytes.
The Laplacian downloads 4,096 bytes and the faces download 13,824 bytes.
Buffer capacity and stream count are the same for every variant.

MrCharlie medians for 2,048 leaves of 8³ cells each are in milliseconds per
pass. The host was pinned to one Xeon Gold 5118 core on the Quadro P400's NUMA
node. The SIMD numbers use GCC 13.3 and `-march=native`. The device build
used CUDA 12.0 and SM 6.1. Each measurement used 16 samples with rotated
variant order after warmup, under the host benchmark lock. CUDA runs also
held the GPU lock.

| Variant | SIMD Laplacian | SIMD faces | CUDA full Laplacian | CUDA full faces |
| --- | ---: | ---: | ---: | ---: |
| 0 (original) | 3.248 | 4.658 | 8.242 | 11.988 |
| 1 | 2.922 | 4.692 | 6.203 | 9.953 |
| 2 | 3.430 | 6.151 | 6.308 | 9.287 |
| 3 | 3.176 | 5.602 | 5.987 | 8.862 |

At 64 leaves, first-difference SIMD sweeps took 43.1 µs for the Laplacian
versus 56.9 µs for the original. At 512 leaves, contiguous SIMD rows took
424 µs versus 497 µs. For batched faces, the original CPU row pass and the
slab implementation were within about 1% at 512 and 2,048 leaves.
The CSV includes all six batch sizes, AVX2-only builds, device-resident times,
quartiles and maximum absolute errors. [MrCharlie timings](../../test_problems/multigrid_gravity/hanawa_mrcharlie_timings.csv)

As an end-to-end comparison, the 64³ `n=3` polytrope sphere test used one
MPI rank on the same core and converged in 38 cycles with both executables.
Four interleaved runs after one warmup per executable gave wall-time medians
of 6.41 s for both CPU versions and 6.68 s versus 6.58 s for the original
and selected CUDA versions. These times include process startup, density
quadrature, the complete multigrid solve, and evaluation of the reference.

The production selection for 8³ blocks uses first-difference sweeps on AVX-512
for up to 64 local blocks of a uniform mesh and contiguous SIMD rows above that.
For a single block the CPU face operator uses rolling planes, as does the AVX2
Laplacian. Larger AVX2 batches and batched CPU face operators use the original
rows. CUDA uses direct reads on SM 8.0 and for single blocks. Larger
batches on the P400 use the z sweep. Other block widths use the original stencil. The benchmark target
builds all alternatives independently of the application.

In an application configured with `OCTOTIGER_WITH_KOKKOS=ON` and
`OCTOTIGER_KOKKOS_SIMD_LIBRARY=KOKKOS`, H&M Poisson uses the same pinned
`kokkos/simd-math` host ABI as hydro. The Laplacian and all three face
orientations use the selected pack. Short final packs load and store only the
valid row elements. In this build, `multigrid_gravity_hanawa_bench kokkos`
compares the selected native CPU schedule (0) with Kokkos SIMD (1) and prints
the lane count. In the four-double AVX build used for the coupled comparison,
the respective 2,048-block medians were 3.277 and 3.391 ms for the Laplacian
and 4.773 and 4.785 ms for the faces.

To reproduce on a CUDA-capable machine, configure a Release build with
`-DOCTOTIGER_WITH_CUDA=ON`, the desired `CMAKE_CUDA_ARCHITECTURES` and
`-DOCTOTIGER_ARCH_FLAG=-march=native`. Choose an idle physical core on the
GPU's NUMA node. Each executable invocation checks every output against the
long-double stencil on ordinary potentials and potentials offset by 10¹².
NaNs in unused diagonal ghosts expose accidental reads outside the axial stencil.

```sh
cmake --build build-mg --target multigrid_gravity_hanawa_bench
for blocks in 1 4 16 64 512 2048; do
    taskset -c 4 build-mg/multigrid_gravity_hanawa_bench cpu "$blocks" 16 25
    taskset -c 4 build-mg/multigrid_gravity_hanawa_bench cuda "$blocks" 16 25
done
```

On Queen Bee, two Slurm jobs ran all four CUDA variants from `3adaff8ef`
at six batch sizes on A100 80 GB PCIe GPUs with GCC 13.2 and CUDA 12.9.41. Job 1236311
used CPU 8 on NUMA node 0 and a GPU on NUMA node 1. Job 1236347 pinned CPU 28
on the GPU's NUMA node 1. The table gives medians for that local placement
at 2,048 blocks. Full passes include packing, transfers and unpacking.

| CUDA implementation | Full Laplacian (ms) | Full faces (ms) | Resident Laplacian (µs) | Resident faces (µs) |
| --- | ---: | ---: | ---: | ---: |
| Original shared tile | 5.757 | 10.023 | 131.8 | 234.6 |
| Direct reads | 3.360 | 7.238 | 110.1 | 160.7 |
| Warp shuffles | 3.391 | 7.143 | 109.4 | 182.4 |
| Z sweep | 3.298 | 7.245 | 141.4 | 244.4 |

The three compact implementations finished within 3% of one another on these
full passes. Direct reads delivered the fastest resident face operator on
both nodes and came within 1% of the fastest resident Laplacian at 2,048 blocks.
The Slurm script builds the native SM 8.0 benchmark and disables PTX JIT.
[Queen Bee timing data](../../test_problems/multigrid_gravity/hanawa_queenbee_timings.csv) ·
[Slurm job](../../test_problems/multigrid_gravity/hanawa_queenbee.slurm)

Queen Bee job 1236485 on qbd488 verified the selected CUDA kernel in the
multigrid solver with the project's Open MPI 5.0.11 build. The uniform and
2:1 AMR manufactured solutions passed, including all three potential ghost
layers. On the isolated `n=3` polytrope, refining from 64³ to 128³ cells
gave relative L2 orders of 3.9485 for potential, 3.9055 for acceleration
and 3.9419 for boundary-face flux. The two solves took 38 and 65 V-cycles,
respectively, with integrated residuals below 1.6 × 10⁻¹².

The H&M polytrope test integrates the independent radial potential and
acceleration over each cell and compares the flux on each exterior face.
The manufactured test checks the entire hydro stage cube against
polynomial volume averages on uniform and 2:1 meshes after each density change.

### Application setup

Configure the Octo-Tiger build with `-DOCTOTIGER_WITH_MULTIGRID_GRAVITY=ON`.
Select `--gravity=multigrid` to evolve self-gravitating gas, for example

```sh
./build/octotiger --config_file=test_problems/sod/sod.ini --gravity=multigrid --disable_analytic=on
```

Fresh runs default to `--gravity=fmm`. Existing `gravity=on` and `gravity=off`
settings select FMM and disable self-gravity, respectively. Restarts restore
the saved gravity selection unless the command line or configuration specifies one.

`--multigrid_order=2|4` applies to both coupled and one-shot solves. It
defaults to 2. A restart restores the saved order unless the command line
or configuration supplies it. Older checkpoints use order 2. The C++
equivalent is `solve_options::spatial_order`.

`--boundary_multipole_degree` selects the highest spherical harmonic degree
for both coupled and one-shot multigrid gravity. It accepts integers from 0
through 15 and defaults to 8. For example,
`--gravity=multigrid --boundary_multipole_degree=12` includes every degree
through 12. Degree 0 uses the monopole. Degree 1 gives the same potential
because the dipole about the center of mass vanishes. Restarts use the saved
degree, or 8 for older checkpoints. An explicit command-line or configuration
value takes precedence.

Multigrid solves from the leaf density before the first Runge–Kutta stage
and refreshes the potential as each stage updates that density. Within a batch
of steps it reuses the MPI hierarchy and the preceding potential as an initial
guess. With the stored Newtonian potential φ satisfying ∇²φ = 4πGρ, the
acceleration is **g** = −∇φ. The momentum source is ρ**g** and the gas-energy
source is **m** · **g**, where **m** = ρ**v** is the cell momentum density.
These sources also equal ρ∇Ψ and ρ**v** · ∇Ψ for the binding potential Ψ = −φ.
The saved `phi` is φ and `pot` is ρφ. Gas energy receives gravitational work
once per stage.

To solve once with the density initialized by the solid-sphere problem, run

```sh
./build/octotiger --config_file=test_problems/sphere/sphere.ini --multigrid_gravity_only --output=gravity
```

The same flag works with `--restart_filename` to use a saved density. The
program forms the tree, runs one isolated gravity solve and writes `gravity.silo`
with native `phi`, `gx`, `gy` and `gz` fields at the grid's simulation time.
The default output is `multigrid_gravity.silo`. Use `--disable_output=on`
to skip the file.

From C++, call `root_client.solve_multigrid_gravity().get()` on a formed,
quiescent tree. Each locality reads its leaf interiors directly from
`grid::U[rho_i]`. After convergence it stores the potential and acceleration
in those leaves' gravity fields. The solve returns the cycle count, residual
and convergence flag. For inputs configured with gravity disabled, it converts
Newton's constant to the grid's mass, length and time units. It does not advance hydro.

The MPI launch must provide one rank per HPX locality and `MPI_THREAD_MULTIPLE`.
The normal executable initializes MPI before HPX in a multigrid-enabled build.
Embedded callers should likewise scope `node_mpi_environment` around HPX.
Each rank retains its block ownership and exchanges refinement bits to
reconstruct the tree topology. Density and gravity fields remain on their
owning rank.

## Supply a density

Call `octotiger::multigrid::solve` collectively on an MPI communicator. Supply
the cell-averaged density and a visitor to receive potential and acceleration
on the rank that owns each uncovered cell. Set `problem::refine` to choose
child blocks by level and octree coordinates. The solver enforces 2:1 nesting.
[Public interface](../../octotiger/gravity/multigrid.hpp) · [Sphere example](../../test_problems/multigrid_gravity/sphere.cpp)

The isolated boundary uses an exterior multipole expansion about the center of
mass. In C++, set `solve_options::boundary_multipole_degree`. The scalar regular
and singular solid-harmonic kernels are adapted from
[spherical_fmm at the imported revision](https://github.com/dmarce1/spherical_fmm/blob/ecaf0e041ff3c3b1be8e4147b632034753b16d2e/src/test.cpp#L134-L204).
For convergence of the expansion, the boundary evaluation points must lie
farther from the center of mass than the most distant source. A fixed
multipole degree can limit accuracy for nonspherical sources. Alternatively, supply
`problem::boundary_potential` to prescribe the potential at the ghost-cell
centers. The result reports the V-cycle count, the volume integral of the
absolute Poisson residual, and whether the requested tolerance was reached.

## Pan P3 DG self-gravity in Octo-Tiger

Build the application with `-DOCTOTIGER_WITH_MULTIGRID_GRAVITY=ON`. For CUDA hydro and gravity kernels on an installation using CPU-only HPX, also set `-DOCTOTIGER_WITH_PAN_CUDA=ON`. A CUDA-enabled Octo-Tiger build supplies those kernels as well.

```sh
octotiger --hydro=pan_dg --gravity=multigrid --problem=PAN_HYDROSTATIC \
  --max_level=1 --min_level=1 --stop_time=0.002
octotiger --hydro=pan_dg --gravity=multigrid --problem=PAN_PERTURBED \
  --hydro_device_kernel_type=CUDA --multigrid_cuda=on \
  --max_level=1 --min_level=1 --stop_time=0.002
```

Each leaf carries 20 total-degree cubic coefficients for density, each momentum component, and energy. The native cell-average multigrid solve supplies an initial potential. The modal solver then solves the LDG Schur system for all 20 source coefficients, using an additive geometric multigrid preconditioner on nested trilinear spaces. It uses alternating LDG traces with the paper's unit jump penalty. The signed weak continuity residual drives a second modal solve for the potential time derivative. Both isolated boundary conditions use spherical multipoles integrated over the entire source polynomial, including sources with zero cell average. [Pan et al., §§3.2–3.6](https://doi.org/10.1016/j.jcp.2026.114807)

The three SSPRK stages evolve gas plus binding energy. Oscillation elimination damps the higher modes of the perturbation about the stationary state and preserves the conserved cell averages. Use `--pan_oe=off` to disable this filter. The built-in hydrostatic test uses constant density and pressure varying with the isolated potential. The perturbed case adds a converging velocity. For a different positive, stationary ideal-gas model, `--pan_equilibrium_initial=on` takes the density and pressure of the native initializer as its reference.

The supported Octo-Tiger configuration is a uniformly refined mesh of leaves, reflecting gas walls, isolated gravity, and a single nonrotating ideal gas. Silo checkpoints include all five modal fields. In a closed gas box with isolated gravity, gravitational energy can still cross the physical boundary. The change in the volume integral of gas plus binding energy balances the reported outward flux integral. The native energy outflow accumulates that flux across steps and restarts.

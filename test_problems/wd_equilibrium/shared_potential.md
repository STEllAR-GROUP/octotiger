# Stellar energy profiles with a shared gravitational potential

A cold white dwarf in hydrostatic equilibrium should produce no heat. In a three-step comparison on MrCharlie, the shared-potential flux reduced the integrated thermal energy used by the equation of state by a factor of 33. Both runs began with identical cell values and ended at the same physical time.

![Radial thermal error for the cold, spherical isentropic and rotating isentropic stars](shared_potential_profiles.png)

Each point averages the absolute error of the cells in one shell. Smaller values mean closer agreement with equilibrium. The cold model uses volume weighting and energy per volume. The two finite-temperature models use mass weighting and energy per mass.

## What changed in the hydro solver

At each face quadrature point, Octo-Tiger now multiplies the numerical mass flux summed over species by the mean of the two reconstructed specific gravitational potentials,

$$
F_{\rho\Phi} = \frac{\Phi_L+\Phi_R}{2}\sum_s F_{\rho_s}.
$$

Previously the HLL solver diffused jumps in the reconstructed $\rho\Phi$ independently of the mass flux. Adjacent cells can reconstruct different values of $\Phi$ at the same quadrature point. In a stationary-face test with zero mass flux, the previous kernel transported 6.85886 code units of gravitational potential-energy flux. The shared-potential kernel gives zero. The divergence of this flux enters the gas-energy update, so the old flux could heat one region and cool another even while conserving total energy. Hydrostatic equilibria make such local errors measurable. [PR #521](https://github.com/STEllAR-GROUP/octotiger/pull/521) · [Gas-energy update](../../src/grid.cpp) · [Hydrostatic benchmarks in Hanawa and Mullen (2025)](https://arxiv.org/abs/2502.18794)

## Ideal-gas-only check

A stationary $n=1.5$ Lane–Emden polytrope provides a check without a WD EOS or radiation. Its ideal gas has $\gamma=5/3$ and should retain $P=K\rho^{5/3}$. We used $\rho_c=1$, $R=1$, $\alpha=1/3.653753736$, $K=0.376522827$ in code units and 50 cells across the diameter. Both fluxes advanced 16 fixed steps of 1/64 to 0.686239 s. Inside the initial radius, the integral of $|u-K\rho^{5/3}/(\gamma-1)|$ dropped from $4.397 \times 10^{46}$ to $3.693 \times 10^{45}$ erg, an 11.9-fold reduction. Here $u$ is internal energy per volume after subtracting kinetic energy. Against the stationary radial Lane–Emden solution, the 25-shell internal-energy error fell only 0.29%, while the cellwise internal-energy error rose 5.03%. The improvement is primarily in preserving the initial adiabat. [Matched-run configuration](../star/ideal_polytrope_profile.ini)

Use the two Release builds described [below](#reproduce-the-cold-profile), both configured with `-DOCTOTIGER_WITH_GRIDDIM=8`. The linked polytrope configuration uses uniform level 3, so the cell width is $2 \times 1.28 / (8 \times 2^3) = 0.04$, giving 50 cells across the diameter. Run each build with the polytrope configuration and its own `hard_dt=0.015625`. Read the 65,752 final cell centers inside the initial radius. For the stationary target, sample the regular $n=1.5$ Lane–Emden density at each center, apply the configured atmosphere floor, and evaluate its ideal-gas internal energy. Normalize both errors by the sampled equilibrium internal energy. Taking the absolute difference after volume averaging in 25 equal-width shells gives 0.04158% and 0.04146%. Taking the absolute difference in each cell before summing gives 0.07948% and 0.08348%.

The stratified $n=4.1$ star with the gas-plus-radiation EOS has a separate matched-time pressure and internal-energy comparison. [IPR star results](../star/README.md)

## Cold one-solar-mass white dwarf

The comparison uses the grid-8 equilibrium case on `master` at `c80b396b0`. The control reverses only the two flux changes in #521. Three fixed steps of 0.0175 code time units reached 0.0598959291 s. The 848 AMR leaves and all initial hydrodynamic fields agreed exactly. The profile includes all 65,752 leaf-cell centers inside the initial stellar radius, grouped into 25 equal-width spherical shells and weighted by cell volume.

Let $q=E_{\rm gas}-|\mathbf{S}|^2/(2\rho)-E_{\rm cold}(\rho)$ be the thermal energy density reconstructed from conserved fields. The equilibrium target is zero. The WD equation of state uses $q$ when $q>10^{-3}E_{\rm gas}$ and uses the thermal tracer $\tau^{5/3}$ otherwise. Integrating $|q|$ separately measures the underlying gas-energy error without cancellation between hot and cold cells. [Independent cold EOS calculation](validate.py)

| Inside the initial stellar radius | Previous flux | Shared potential |
|---|---:|---:|
| Thermal energy used by the EOS, erg | 2.036 × 10⁴⁶ | 6.171 × 10⁴⁴ |
| Integral of absolute thermal residual, erg | 1.214 × 10⁴⁷ | 5.914 × 10⁴⁵ |
| Signed integral of thermal residual, erg | −3.177 × 10⁴⁴ | −3.228 × 10⁴⁴ |
| Relative error of the total gas-energy profile | 1.933 × 10⁻⁴ | 2.127 × 10⁻⁴ |

The absolute thermal residual fell by a factor of 20.5 and decreased in 24 of 25 shells. In the outermost shell ($0.96R$ to $R$) it increased by 1.64%.

The last row compares each shell’s mean gas energy with its own initial value. It sums the absolute changes with shell-volume weights and divides by the initial gas energy inside the star. With the old flux, artificial heating partly canceled changes in cold degeneracy energy. For example, the central shell lost $1.06 \times 10^{23}$ erg/cm³ of cold energy and gained $2.05 \times 10^{22}$ erg/cm³ of thermal energy. With the shared potential, those changes were $-1.01 \times 10^{23}$ and $-5.99 \times 10^{20}$ erg/cm³. The apparent advantage of the old total depends on shell width. Using 12 shells, the shared-potential total gas-energy error falls by 6.2%.

## Reproduce the cold profile

Build `c80b396b0` twice, applying `git revert --no-commit 520774a5d` in a separate checkout for the previous-flux control. Use the same Release configuration and grid dimension 8. Run each executable in its own output directory using the absolute path to [equilibrium.ini](equilibrium.ini) and the additional flag `--hard_dt=0.0175`. The measurements used three HPX workers and CPU legacy hydro and gravity kernels. The standard regression fixture uses its own adaptive timesteps.

```sh
python3 shared_potential_profile.py before/X.0.silo before/final.silo after/final.silo > cold.csv
```

The script accepts `--silo-library` for a non-system Silo installation. The output records the shell volumes, cell counts and energy densities. [Measured profile](shared_potential_profile.csv)

## Finite-temperature carbon stars

The spherical and rotating one-solar-mass Helmholtz models used in #521 provide an independent check. Each starts with an isentropic interior, a central temperature of 10 MK and 100 finest cells across the equatorial diameter. The original models and their initial fields are common to both fluxes. The evolved checkpoints are from two natural CFL steps. Elapsed times before and after were 0.0212785 and 0.0212808 s for the sphere, and 0.0226814 and 0.0226819 s for the rotating star. These runs use the Helmholtz EOS branch with the two #521 flux changes applied. [Stellar model and evolution driver](https://github.com/STEllAR-GROUP/octotiger/tree/aecb75f27ef69f160ccb3e0e6cacb6fb4230051b/test_problems/helmholtz/stars)

For each cell, let $u=E_{\rm gas}/\rho-|\mathbf{v}|^2/2$ and let $u_{\rm ad}(\rho)$ be the specific internal energy on the model’s independently tabulated Timmes adiabat. The residual measures the change in $u$ beyond that expected from adiabatic compression,

$$
\delta u = (u_t-u_0)-[u_{\rm ad}(\rho_t)-u_{\rm ad}(\rho_0)].
$$

The plotted shell values and the table use initial cell mass to weight $|\delta u|$. Cells initially above the model’s isothermal-envelope density contain more than 99.9999% of the grid mass in each star. A separate estimate using trapezoidal pressure work, $-\tfrac12(P_t+P_0)(1/\rho_t-1/\rho_0)$, gives the same reductions to within 0.002 percentage points.

| Mean absolute adiabatic error, erg/g | Previous flux | Shared potential | Reduction |
|---|---:|---:|---:|
| Spherical carbon star | 7.527 × 10¹² | 1.272 × 10¹¹ | 98.31% |
| Rotating carbon star | 7.070 × 10¹² | 7.800 × 10¹¹ | 88.97% |

The error falls in all 20 spherical-model shells and 19 of 20 rotating-model shells. In the outermost rotating shell it rises by 0.04%. The table includes that shell. [Shell measurements](../rotating_star/helmholtz_energy_profile.csv)

The original Helmholtz solver base was `ba08a3ab5`. The model checkout `aecb75f27` adds the validation drivers. Use its previous-flux build and a second build with the two flux-header changes from `520774a5d` applied. The archived stellar patch and that commit have the same stable Git patch ID. Configure both builds with `-DOCTOTIGER_WITH_GRIDDIM=8` because the driver assumes eight cells per block along each axis when converting `--cells` to `xscale`. To generate the paired checkpoints, use each executable with the same generated model, 100 cells per equatorial diameter and an inclusive stop step of 1. The following commands use the spherical model. Substitute `models/rotating` for the rotating star and use separate output directories. The profile script uses NumPy, SciPy and Silo.

```sh
driver="$helmholtz_checkout/test_problems/helmholtz/stars/evolve.py"
python3 "$driver" --model models/sphere --cells 100 --stop-step 1 --threads 4 \
    --binary "$previous_binary" --output before
python3 "$driver" --model models/sphere --cells 100 --stop-step 1 --threads 4 \
    --binary "$shared_potential_binary" --output after
python3 ../rotating_star/helmholtz_energy_profile.py "$helmholtz_checkout" \
    models/material.npz models/sphere/model.json \
    before/X.0.silo before/final.silo after/final.silo > sphere.csv
```

## Which regression answers changed

The grid-8 comparison uses the references on master after the November 24 update at `201329e7a`. The #521 merge (`9819b2862`) and its first parent (`de83c674b`) use identical test data (`edc3af84`). The parent reproduces the old grid-8 rotating-star and IPR-star answers. The merge reproduces the differences seen on master. Removing just the two flux changes from master restores 43 of the 44 previously failing CPU checks with the original references on MrCharlie.

| Regression | Stored answer affected |
|---|---|
| Ideal-gas rotating polytrope | Analytic field norms and grid-8 final Silo fields |
| Rotating star with the cold WD EOS | Grid-8 gas-energy and second-species norms |
| [Star with the IPR EOS](../star/README.md) | Step-11 timestep, wave and velocity diagnostics, and final Silo fields |
| Cold WD equilibrium | Grid-8 final Silo fields |

The cold WD equilibrium case has an additional platform dependence. With the reference math library, the pre-#521 control reproduces the original final checkpoint and an independent post-#521 run reproduces the new one at the existing Silo tolerance. MrCharlie’s native glibc 2.39 produces a different rounded `asinh` in the cold pressure calculation. Replacing that one function result reproduced all 10,166 initial gas-energy discrepancies. The updated reference preserves the generator’s math convention. The native field comparison remains sensitive to this difference and the physical checks pass. [WD reference provenance](https://github.com/dmarce1/octotiger-testdata/blob/a5ba1b693e9163e94639a5caa01b181c062fdfc4/wd_equilibrium_provenance.json)

### Grid-16 ideal-gas rotating star

On the same seed and legacy CPU kernels, eight stored field-norm pairs already differed on the first parent. Each changed again across the #521 merge. At the merge, all 36 printed values (12 fields, three norms per field) match master on the legacy, Vc and Kokkos CPU backends. The table shows the L₁ and L₂ values used by CTest. Both norms of the potential and the three unpopulated species matched throughout. The separately printed potential maximum changed across #521.

| Field | Stored before #521 | First parent of #521 | #521 merge and master |
|---|---|---|---|
| Density | 8.315855e−6, 5.527682e−5 | 8.315850e−6, 5.527681e−5 | 8.260826e−6, 5.440473e−5 |
| Gas energy | 1.613169e−6, 1.458050e−5 | 1.613231e−6, 1.458106e−5 | 1.616121e−6, 1.469840e−5 |
| Thermal tracer | 3.657545e−6, 2.384480e−5 | 3.657679e−6, 2.384556e−5 | 3.634942e−6, 2.388436e−5 |
| $x$ momentum | 2.230570e−6, 1.749989e−5 | 2.230564e−6, 1.749960e−5 | 2.290137e−6, 1.814973e−5 |
| $y$ momentum | 2.230590e−6, 1.749979e−5 | 2.230564e−6, 1.749960e−5 | 2.290137e−6, 1.814973e−5 |
| $z$ momentum | 1.796048e−6, 1.730076e−5 | 1.796048e−6, 1.730081e−5 | 1.851175e−6, 1.777719e−5 |
| First species | 8.315855e−6, 5.527682e−5 | 8.315850e−6, 5.527681e−5 | 8.260825e−6, 5.440473e−5 |
| Second species | 5.219349e−13, 2.761273e−12 | 5.219348e−13, 2.761273e−12 | 5.220242e−13, 2.762000e−12 |

The eight earlier discrepancies came from the gravity dipole correction in #509. We built the first parent of #521 twice, with the same grid-16 configuration, initial binary and rotating-star options. For the control, we reversed only `68e50a026`, which corrects the contraction of source dipole components in the gravity solve for the density time derivative (`DRHODT`). That control retained the corrected PPM reconstruction. At the final time of 0.1 it reproduced **all 36** values in the archived PPM run at the solver’s printed precision, including asymmetric $x$ and $y$ momentum norms. With the corrected gravity kernel the two momentum norms agree at that precision. [Gravity source change](https://github.com/STEllAR-GROUP/octotiger/commit/68e50a0262ea065d5433fac8204be61436198cde) · [Species reconstruction history and accuracy](../rotating_star/species_reconstruction.md)

The independent accuracy check uses known dipole fields, including Cartesian derivatives of the Newtonian potential. With the old contractions the scalar kernel failed 598 of 1,740 checks and the grid-16 legacy solver failed 12,326 of 49,152. Both passed every check on MrCharlie at the #521 merge, whose gravity source is identical to its first parent. These comparisons establish the accuracy of the gravity calculation even where an individual stellar norm increased. To reproduce the negative control, apply `git revert --no-commit 68e50a026` in a disposable checkout of `de83c674b`. In each build run `fmm.dipole`, `fmm.legacy_dipole` and the grid-16 legacy rotating-star fixture. [Analytic kernel checks](../fmm/dipole.cpp) · [Legacy interior and boundary checks](../fmm/legacy_dipole.cpp)

With the refreshed expectations, the grid-8 rotating-star and IPR fixtures passed 70 of 70 checks in the regular CPU build. The Kokkos CPU build passed all 31 checks for the ideal-gas and WD rotating-star fixtures. On grid 16, all 36 field assertions passed across the three CPU backends.

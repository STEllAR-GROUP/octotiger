# IPR star and the shared-potential reference update

The IPR regression evolves a self-gravitating, nonrotating star with an ideal-gas-plus-radiation-pressure equation of state. With the shared-potential flux from #521, its internal-energy and pressure profiles stayed modestly closer to hydrostatic equilibrium at both matched outputs. Its density profile moved slightly farther from equilibrium. [Flux change and other stellar comparisons](../wd_equilibrium/shared_potential.md)

![IPR energy profile and change in each spherical shell’s contribution to the pressure and energy errors](ipr_energy_profile.png)

The two evolved profiles nearly overlap on the scale of the star. In the right panel, negative values mean the shared-potential flux brought that shell closer to equilibrium. Summing the points gives the change in the whole-star percentage error. Most of the reduction comes from the inner quarter of the stellar radius.

## Matched-time comparison

The comparison uses the registered [star configuration](star.ini) on `c80b396b0` and the same source with only the two #521 flux changes reversed. The ordinary regression stops after 11 adaptive steps, which end at different times with the two fluxes. For the accuracy comparison, both runs took 12 equal steps of 0.61328125 code units and reached 11726.84093 s. They started with identical values in all 13 saved physical fields, zero momentum and the same 176 AMR leaves. The leaf coordinates matched at each saved output. Hydro and gravity used the legacy CPU kernels. Radiation pressure contributes to the EOS and radiation transport is off.

| Relative radial profile error | Initial | Previous flux | Shared potential |
|---|---:|---:|---:|
| Internal-energy density | 0.1703% | 11.4795% | 11.3862% |
| Pressure | 0.1731% | 11.2339% | 11.1669% |
| Mass density | 0.1419% | 6.3475% | 6.3909% |

At this time, the internal-energy error fell by 0.0933 percentage points (0.81% relative), and the pressure error fell by 0.0670 percentage points (0.60% relative). At the earlier matched time of 9772.36744 s, internal-energy error fell from 9.6010% to 9.5094% and pressure error from 9.3749% to 9.3049%. The energy and pressure rankings also hold with 8 and 24 shells, and for cellwise absolute errors before shell averaging.

The target is the regular $n=4.1$ Lane–Emden solution, integrated independently and sampled at the same leaf-cell centers as the output. Its pressure is $P=K\rho^{1+1/n}$. To obtain the target internal-energy density, solve the mixed EOS for temperature. For the simulation output first subtract kinetic energy from the stored gas energy, then invert the same EOS to recover pressure,

$$
P=\mathcal R\rho T + aT^4/3,\qquad
u=\mathcal R\rho T/(\gamma-1) + aT^4.
$$

Here $\gamma=5/3$, $\mathcal R=k_B/(\mu m_H)$, $\mu=2.13/(1+1.38)$, and $a=4\sigma/c$. The pressure reconstruction applies the configured internal-energy floor. The hydrostatic reference uses the unfloored equilibrium inside the model’s truncation radius of 50 code units. The solver’s floor exceeds the equilibrium internal energy near the surface. The initial column quantifies the discrepancy already present before evolution. [EOS initialization](../../src/physcon.cpp)

The 16 equal-width spherical shells contain 45,928 leaf-cell centers inside the initial stellar radius. For each field the table reports $\sum_j V_j |\bar f_j-\bar f_{\mathrm{eq},j}|/\sum_j V_j\bar f_{\mathrm{eq},j}$. Both profiles use the same shell volumes and cell-volume weights. [Shell values](ipr_equilibrium_profile.csv)

## Central cells

There is no cell center at the origin. The eight nearest cells are at $r/R=0.02706$. Their mean internal-energy density is **26.69% below equilibrium with the old flux and 27.25% below with the shared potential**. The mean density deficits are 24.53% and 23.29% respectively. Averaging the entire first radial bin instead gives energy deficits of 22.88% and 22.69%. The shell and the innermost cells therefore give different rankings.

Part of the near agreement at the center is cancellation. At each run’s final density, holding the initial central-cell entropy fixed gives temperatures of 8.349 and 8.415 MK. The actual temperatures are 8.991 and 8.898 MK. Relative to that local adiabatic estimate, the old energy density is 14.28% high and the corrected value is 10.51% high. The old excess thermal energy partly offsets the deficit caused by lower density. The initial IPR model has a radial entropy gradient, so this fixed-cell diagnostic includes material moving through the cells. The scale length $\alpha=3.024$ spans 1.94 finest cells in both runs. At the initial central-cell locations, a centered difference on the exact sampled equilibrium gives an outward pressure acceleration of 2776 cm/s², versus 3585 cm/s² from the continuum gradient. This illustrates the size of the core gradients relative to the grid. The evolution uses reconstructed face fluxes, so this estimate alone cannot assign the common density loss to a particular term in the solver. At the final output the local velocity points inward in both runs.

## Reproduction

Use the two builds described in the [shared-potential control](../wd_equilibrium/shared_potential.md). Run each executable from its own output directory with the registered IPR fixture options and add `--hard_dt=0.61328125 --stop_step=11`. The stop step is inclusive. Set `--stop_step=9` in a second pair of directories for the ten-step comparison at 9772.36744 s. The refreshed step-11 regression strings and final Silo come from the standard adaptive fixture. To reproduce the profile table, run the following from this directory, with a shared Silo installation available.

```sh
python3 ipr_equilibrium_profile.py before/X.0.silo before/final.silo after/final.silo > profile.csv
```

The [profile script](ipr_equilibrium_profile.py) prints the three relative errors per phase to standard error and accepts `--silo-library PATH`.

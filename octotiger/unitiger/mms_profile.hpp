// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/riemann_solver.hpp"
#include "octotiger/config/export_definitions.hpp"

#include <array>
#include <memory>

namespace unitiger_mms {

enum class material { ideal, wd, ipr };

// Defaults reproduce the mixed gas/radiation campaign with its five species.
// Mass, length and time units are 1.6e19 g, 3e7 cm and 1 s respectively.
struct eos_parameters {
    material kind = material::ideal;
    double cold_a = 1.0, cold_b = 1.0;
    double gas_constant = (1.380658e-16 / 1.6733e-24) / (3.e7 * 3.e7);
    double radiation_constant = (4.0 * 5.67051e-5 / 2.99792458e10) * (3.e7 / 1.6e19);
    std::array<double,5> inverse_mu = {2.0, 3.0/4.0, 7.0/12.0, 9.0/16.0, 11.0/20.0};
};

// Finite-volume cell averages on [-1/2,1/2]^3. The last index varies fastest.
class OCTOTIGER_EXPORT profile {
public:
    profile(int grid_size, unitiger_riemann::solver selected,
        unitiger_riemann::energy_flux energy=unitiger_riemann::energy_flux::gas_plus_potential);
    profile(int grid_size, unitiger_riemann::solver selected,
        unitiger_riemann::energy_flux energy, eos_parameters eos);
    ~profile();
    void state(double time, int field, double* values);
    void source(double time, int field, double* values);

private:
    struct implementation;
    std::unique_ptr<implementation> impl_;
};

inline constexpr const char* profile_description(material kind=material::ideal) {
    if (kind==material::wd)
        return "Filtered 4D Fourier MMS (seed 519, period 1). Cold electron pressure/energy from the "
               "Chandrasekhar EOS at the manufactured density, with thermal energy q^7 and tau=q^5. "
               "State and Euler fluxes are sampled on 18^4 Fourier nodes and cell-averaged spectrally.";
    if (kind==material::ipr)
        return "Filtered 4D Fourier MMS (seed 519, period 1). Prescribed temperature T=T0*q, "
               "five variable species fractions, gas plus LTE radiation pressure and energy; "
               "T0 gives unit internal energy density at mean rho=1 and equal mass fractions. "
               "The 18^4 transform resolves all state and flux products.";
    return "Periodic space and time (period 1). Independent deterministic random complex modes "
           "(mt19937_64 seed 519); radial raised-cosine filter "
           "0.5*(1+cos(pi*|k|/sqrt(3))) for 0<|k|<sqrt(3). "
           "Hermitian 4D FFTW synthesis on 18^4 nodes resolves all nonlinear flux products "
           "(maximum per-axis wavenumber 8). Ideal gas gamma=7/5; rho>0, eint=q^7, tau=q^5; "
           "five species sum to rho. Source is d_t U + div F by spectral differentiation, "
           "including x cross grad(p) for angular momentum. Fourier box integrals give "
           "exact cell averages of the state and forcing up to roundoff.";
}

} // namespace unitiger_mms

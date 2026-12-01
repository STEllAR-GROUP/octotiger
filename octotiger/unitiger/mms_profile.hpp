// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/riemann_solver.hpp"
#include "octotiger/config/export_definitions.hpp"

#include <memory>

namespace unitiger_mms {

// Finite-volume cell averages on [-1/2,1/2]^3. The last index varies fastest.
class OCTOTIGER_EXPORT profile {
public:
    profile(int grid_size, unitiger_riemann::solver selected,
        unitiger_riemann::energy_flux energy=unitiger_riemann::energy_flux::gas_plus_potential);
    ~profile();
    void state(double time, int field, double* values);
    void source(double time, int field, double* values);

private:
    struct implementation;
    std::unique_ptr<implementation> impl_;
};

inline constexpr const char* profile_description() {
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

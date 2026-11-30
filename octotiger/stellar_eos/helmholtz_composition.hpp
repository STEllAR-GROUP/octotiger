// Compute the mean ion mass and charge for the Helmholtz gas EOS.
// Distributed under the Boost Software License, Version 1.0 (see LICENSE).
#pragma once

#include <cmath>
#include <utility>

#include "octotiger/options.hpp"

template<class SpeciesDensity>
std::pair<double, double> helmholtz_composition(double rho, SpeciesDensity const &speciesDensity) {
    double ions = 0.0;
    double electrons = 0.0;
    auto const &options = opts();
    for (integer s = 0; s < options.n_species; ++s) {
        double const abundance = speciesDensity(s) / options.atomic_mass[s];
        ions += abundance;
        electrons += options.atomic_number[s] * abundance;
    }
    return {rho / ions, electrons / ions};
}

inline double helmholtz_internal_energy(double total, double kinetic, double tau, double gamma,
        double threshold) {
    double const internal = total - kinetic;
    return internal <= threshold * total ? std::pow(tau, gamma) : internal;
}

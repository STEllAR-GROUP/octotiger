// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/config/export_definitions.hpp"
#include "octotiger/options.hpp"
#include "octotiger/geometry.hpp"

#include <cmath>
#include <vector>

OCTOTIGER_EXPORT std::vector<double> radiation_static_init(double x, double y, double z, double dx);

namespace radiation_static {
// Dimensionless periodic Gaussian, with c = 1.
inline constexpr double gaussian_length = 2.;
inline constexpr double gaussian_width = .2;
inline constexpr double gaussian_background = 1.;
inline constexpr double gaussian_amplitude = .01;
inline constexpr double gaussian_chi = 5.;

// Ensman (1994), sections 4.1 and 4.2. CGS. The radius follows
// Figure 4, the stated mass, optical depth and diffusion time.
inline constexpr double sphere_radius = 2.e14;
inline constexpr double sphere_density = 3.e-11;
inline constexpr double exterior_density = 1.e-10 * sphere_density;
inline constexpr double sphere_chi = 1.19e-11; // total extinction per cm
inline constexpr double heating_absorption = 1.e-5; // fractions of total extinction
inline constexpr double cooling_absorption = 1.e-7;
inline constexpr double luminosity = 1.e38;
inline constexpr double initial_luminosity = 3.16e36;
inline constexpr double initial_surface_temperature = 800.;

inline constexpr double absorption_fraction(problem_type p) {
    return p == ENSMAN_HEATING ? heating_absorption : p == ENSMAN_COOLING ? cooling_absorption : 0.;
}

void reflect(std::vector<std::vector<real>>& u, geo::face face);
void exchange(std::vector<std::vector<real>>& u, const std::vector<real>& rho,
    std::vector<real>& gas, std::vector<real>& tau, double dt, bool predictor);

inline constexpr double sphere_extinction(double rho) {
    return (sphere_chi / sphere_density) * rho;
}

// Heating only. Each of the eight cells touching the origin receives
// one octant of the luminosity. This is dE/dt, before any RK weights.
inline double heating_source(double dx) {
    return luminosity / (8. * dx * dx * dx);
}
} // namespace radiation_static

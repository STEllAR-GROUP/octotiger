// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/pan_dg_config.hpp"
#include <array>
#include <cstddef>

namespace octotiger::test_problems { class polytropic_star; }

namespace octotiger::pan_dg {

// Stride between modes, including across field boundaries. All limiting
// preserves mode zero exactly. The optional reference pressure has 20 modes
// with the same stride as the hydro state.
double limit_positive_cell(double* state, std::size_t stride, double gamma,
    double* reference_pressure = nullptr,node_rule nodes=node_rule::legendre);

void project_star_cell(const test_problems::polytropic_star& model,
    const std::array<double,3>& relative_center, double dx, double mean_rho,
    double mean_egas, double* state, std::size_t stride, double gamma,
    double* reference_pressure = nullptr,node_rule nodes=node_rule::legendre,
    double* tracer = nullptr,double mean_tracer=0);

// Limit density before applying the Poisson solve. Once phi is available,
// thermal limiting keeps the complete density polynomial fixed and changes
// gas and total energies by identical amounts at each higher mode.
double limit_density_cell(double* rho, std::size_t stride,node_rule nodes=node_rule::legendre);
bool limit_thermal_cell(double* conserved, double* gas_energy,
    std::size_t stride, double gamma,node_rule nodes=node_rule::legendre);

}

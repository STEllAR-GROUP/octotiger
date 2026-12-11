// Distributed under the Boost Software License, Version 1.0.
#pragma once
#include "octotiger/unitiger/pan_dg_config.hpp"

#include <cstddef>

namespace octotiger::pan_dg {
// Periodic Cartesian P3 mesh. State (rho, momentum, gas energy) uses
// [field][mode][cell]. Supply the stationary density and pressure projections
// in [mode][cell] order. Poisson's equation uses the mean-neutralized density.
// If requested, return the integral of the final conservative energy field.
double advance_gravity_simd(double* state, const double* rho_eq, const double* p_eq,
    int n, double dx, double gamma, double four_pi_G, double dt, int steps, int threads,
    double* total_energy = nullptr);
double advance_gravity_simd(double* state, const double* rho_eq, const double* p_eq,
    int n, double dx, double gamma, double four_pi_G, double dt, int steps, int threads,
    double* total_energy, const evolution_options& options);
#ifdef OCTOTIGER_HAVE_CUDA
double advance_gravity_cuda(double* state, const double* rho_eq, const double* p_eq,
    int n, double dx, double gamma, double four_pi_G, double dt, int steps,
    double* total_energy = nullptr);
double advance_gravity_cuda(double* state, const double* rho_eq, const double* p_eq,
    int n, double dx, double gamma, double four_pi_G, double dt, int steps,
    double* total_energy, const evolution_options& options);
#endif

// Change between gas and conservative energy by adding sign * P[(rho-mean) phi / 2].
void convert_energy(double* out,const double* energy,const double* rho,const double* phi,
    double mean,double sign,std::size_t cells,int threads);

// Validate gas and optional equilibrium traces. Pass two null reference fields
// for a reference-free octree. Periodic equilibrium evolution requires both.
std::size_t gravity_cells(const double* state, const double* rho_eq, const double* p_eq,
    int n, double dx, double gamma, double four_pi_G, double dt, int steps,node_rule rule=node_rule::legendre,
    bool dual_energy=false,double sw1=0.001);
}

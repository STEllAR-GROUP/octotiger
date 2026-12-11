// Distributed under the Boost Software License, Version 1.0.
#pragma once
#include <cstddef>
#include "octotiger/unitiger/pan_dg_config.hpp"

namespace octotiger::pan_dg {
// Host layout is [field][mode][cell], with z contiguous. The returned time
// covers the resident SSPRK stages, including the final device synchronization.
double advance_cuda(double* host_state, int n, double dx, double gamma, double dt,
    int steps, bool analytic_boundary = false, bool oe = false);
double advance_cuda(double* host_state, int n, double dx, double gamma, double dt,
    int steps, bool analytic_boundary, const evolution_options& options);
void periodic_euler_positivity_cuda(double* state,int cells,double gamma,node_rule rule,
    bool cell_major,int* invalid,const int* selected=nullptr,int selected_count=0);
double advance_fv_euler_cuda(double* state,int n,double dx,double gamma,double dt,
    int steps,bool analytic,const evolution_options& options);
// Device-resident periodic gravity sensor. perturb has 100*cells entries and
// workspace has 12*cells+5*min(cells,128)+15 entries.
void gravity_oe_cuda(double* state,const double* gas,const double* rho_eq,const double* total_eq,
    double* perturb,double* workspace,int n,double dx,double gamma,double dt);
}

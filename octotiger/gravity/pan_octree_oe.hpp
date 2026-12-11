// Distributed under the Boost Software License, Version 1.0.
#pragma once
#include "octotiger/gravity/pan_exchange.hpp"

namespace octotiger::pan_dg {
// The reference is in the same conservative variables as the stage (including
// gravitational binding energy). Null reference arrays represent zero.
struct octree_oe_block {
    double* state;
    const double *rho_eq, *total_energy_eq;
    double* gas_energy;
    double* scratch;
    double dx{};
    bool outflow=false;
    const double* gas_energy_eq=nullptr;
    bool dual_energy=false;
    double sw1=0.001;
};
struct oe_stage_context {
    const std::vector<std::array<int,3>>& leaf_coordinates;
    const char* integrator;
    double time;
    int step,stage;
};
void apply_octree_linear(MPI_Comm,pan_exchange&,const std::vector<octree_oe_block>&,
    int n,double gamma,bool cuda=false);
void apply_octree_oe(MPI_Comm,pan_exchange&,const std::vector<octree_oe_block>&,
    int n,double dx,double gamma,double dt,bool cuda,const oe_stage_context* context=nullptr);
}

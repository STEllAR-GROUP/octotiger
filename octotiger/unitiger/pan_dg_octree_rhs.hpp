// Distributed under the Boost Software License, Version 1.0.
#pragma once
#include "octotiger/unitiger/pan_dg_numerics.hpp"
#include "octotiger/unitiger/pan_dual_energy.hpp"
#include <cstddef>
#include "octotiger/unitiger/pan_dg_config.hpp"
#include "octotiger/unitiger/pan_subcell.hpp"
namespace octotiger::pan_dg {
// Local modal arrays [mode][cell]. gas points to the five-field RK stage;
// energy supplies the recovered gas energy used for pressure and HLLC.
// Gradient arrays have three consecutive modal fields. phi and g are total,
// delta_g excludes the reference field. g_dot is the gradient of phi_dot.
struct octree_rhs_input {
    const double *gas, *energy, *rho_eq, *p_eq, *phi, *g, *delta_g, *phi_dot, *g_dot;
    // One exterior trace per side (2*axis+upper), null at a reflecting wall.
    // [slot][face mode][i][j], tangential axes (axis+1)%3,(axis+2)%3.
    // slots 0..4 gas, 5 equilibrium pressure, 6 phi, 7 g_normal,
    // 8 phi_dot, 9 g_dot_normal (positive coordinate components).
    const double* ghost[6];
    int n;
    double dx,gamma,four_pi_G;
    // Physical LDG Dirichlet data [phi, phi_dot][face_mode][i][j].
    const double* wall_phi[6]{};
    bool outflow=false;
    double* outward_hydro=nullptr;
    // On a coarse hydro face ghost holds four consecutive fine leaf panels.
    // Scalar LDG exchanges always return a single panel in the local basis.
    bool finer[6]{};
    bool coarser[6]{};
    // Optional equilibrium gas energy. On this path slot 5 carries energy
    // so gas and reference traces use identical interpolation arithmetic.
    const double* eq_energy=nullptr;
    node_rule nodes=node_rule::legendre;
    subcell_view fv{};
    // Received compact face states for selected neighbors. The integer
    // map follows ghost's panel/cell order. Each selected entry has the five
    // gas traces and optional hydrostatic reference energy on 7x7 subfaces.
    const int* fv_index[6]{};
    int fv_faces[6]{};
    const double* fv_face[6]{};
    bool periodic=false;
    bool euler_only=false;
    int trace_slots=10;
    // Without a prescribed hydrostatic reference use the physical pressure
    // and full gravity in the momentum equation; energy retains the LDG flux.
    bool has_reference=true;
    // Reference-free dual-energy states append tau as field 5. The same
    // slot carries tau on ghost/FV faces in place of the reference data.
    bool dual_energy=false;
    double dual_energy_sw1=0.001;
};
inline constexpr int face_modes=10, trace_fields=10;
UNITIGER_HD constexpr int face_mode(int b,int c) { return (b+c)*(b+c+1)/2+c; }
UNITIGER_HD inline double face_trace(const double* trace,int slot,int ij,int n,
        double x,double y) {
    const double* field=trace+slot*face_modes*n*n+ij;
    double v=0;
    for (int b=0;b<4;++b) for (int c=0;c<4-b;++c)
        v+=field[face_mode(b,c)*n*n]*legendre(b,x)*legendre(c,y);
    return v;
}
// With phi_dot=null, compute the density residual alone. Otherwise return all
// five fields and the outward total energy flux integrated over the walls.
void octree_rhs_simd(const octree_rhs_input&,double* rhs,double* outward);
void octree_rhs_cuda(const octree_rhs_input&,double* rhs,double* outward);
void octree_rhs_cuda_device(const octree_rhs_input&,double* rhs);
}

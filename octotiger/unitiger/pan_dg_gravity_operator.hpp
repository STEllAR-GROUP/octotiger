// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/pan_dg_numerics.hpp"

namespace octotiger::pan_dg {
// Mode-major scalar fields, with three consecutive modal fields per gradient.
// Pass a null phi_dot to compute only the scalar density residual for (3.24).
void gravity_rhs_simd(const double* gas, const double* gas_energy, const double* rho_eq,
        const double* p_eq, const double* phi, const double* g_eq, const double* g_delta,
        const double* phi_dot, const double* g_dot, double* rhs, int n, double dx,
        double gamma, double four_pi_G, int threads);

// All face fluxes use the positive Cartesian axis as their normal. Both
// neighbors must use this same pressure in the equilibrium part of (3.23).
template<class T>
UNITIGER_HD inline T equilibrium_face_pressure(T left, T right) {
    return (left + right) * 0.5;
}

// Pan et al. (3.20). The incoming states contain gas energy recovered by
// modal projection, as in (3.32), and both equilibrium pressures are positive.
template<class T>
UNITIGER_HD inline void gravity_hllc(const T* left, const T* right, T pe_left,
        T pe_right, int axis, double gamma, T* face_flux) {
    const T pressure_star = equilibrium_face_pressure(pe_left, pe_right);
    const T scale_left = pressure_star / pe_left;
    const T scale_right = pressure_star / pe_right;
    T scaled_left[fields], scaled_right[fields];
    for (int f = 0; f < fields; ++f) {
        scaled_left[f] = left[f] * scale_left;
        scaled_right[f] = right[f] * scale_right;
    }
    hllc(scaled_left, scaled_right, axis, gamma, face_flux);
}

// The part of (3.23) multiplying the test function. The weak pressure
// derivative is included by subtracting mean_ratio * p_eq from the normal
// momentum flux in the volume, and mean_ratio * p_eq_star at the face.
// g_delta denotes the positive gradient of the perturbation potential.
template<class T>
UNITIGER_HD inline T gravity_momentum_source(T rho, T rho_eq, T mean_ratio,
        T dp_eq_dx, T g_delta) {
    return (rho / rho_eq - mean_ratio) * dp_eq_dx - rho * g_delta;
}

// Add to the gas energy flux, (3.34)-(3.35). At faces use the mass flux
// from gravity_hllc and the same traces of phi and g as the Poisson solver.
template<class T>
UNITIGER_HD inline T gravity_energy_flux(T mass_flux, T phi, T g, T phi_dot,
        T g_dot, double four_pi_G) {
    return mass_flux * phi + (phi * g_dot - phi_dot * g) * (0.5 / four_pi_G);
}
} // namespace octotiger::pan_dg

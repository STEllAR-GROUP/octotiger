// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/hydro_impl/flux.hpp"
#include "octotiger/unitiger/riemann.hpp"
#include "octotiger/unitiger/riemann_solver.hpp"

namespace unitiger_riemann {

template<int D, class Physics, class Point, class Output>
void hllc_point(const std::vector<double>& left, const std::vector<double>& right, int dim,
        const Point& point, const Point& grid_velocity, Output& result,
        double& am, double& ap, fallback_counts* counts,
        energy_flux energy = energy_flux::gas_plus_potential) {
    const method used = face_flux<D, Physics>(left, right, dim, point, grid_velocity[dim], result, am, ap, energy);
    if (used != method::hllc && counts) {
        if (used == method::hll) ++counts->hll;
        else ++counts->exact;
    }
}

// Select the solver once per RK stage, outside the quadrature loops.
template<int D, int N, class Physics, class Flux>
timestep_t flux(solver selected, hydro_computer<D, N, Physics>& computer,
        const hydro::state_type& u, const hydro::recon_type<D>& q, Flux& f,
        hydro::x_type& x, safe_real omega, fallback_counts* counts = nullptr,
        energy_flux energy = energy_flux::gas_plus_potential) {
    if (selected == solver::legacy) return computer.flux(u, q, f, x, omega);
    auto hllc = [counts,energy](const auto& left, const auto& right, int dim, const auto& point,
            const auto& grid_velocity, auto& result, safe_real& am, safe_real& ap) {
        hllc_point<D, Physics>(left, right, dim, point, grid_velocity, result, am, ap, counts, energy);
    };
    return hydro::integrate_face_fluxes<D, N>(q, f, x, omega, computer.get_nf(), hllc);
}

} // namespace unitiger_riemann

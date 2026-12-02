// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/hydro_impl/flux.hpp"
#include "octotiger/unitiger/riemann.hpp"
#include "octotiger/unitiger/riemann_solver.hpp"
#include "octotiger/unitiger/shock_sensor.hpp"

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

// The historical two-wave solver returns a gas-energy flux. For WENO
// quadrature, transport gravitational energy with the numerical mass flux
// through this very point, before averaging the fluxes over the face.
template<int N, class Phys, class Point, class Output>
void legacy_weno_point(const std::vector<double>& left, const std::vector<double>& right, int dim,
        Point& point, Point& grid_velocity, Output& flux, double& am, double& ap, energy_flux energy) {
    hydro::legacy_face_flux<N,Phys>(left, right, dim, point, grid_velocity, flux, am, ap);
    if (energy == energy_flux::gas_only && flux.size() > Phys::spc_i) {
        double mass = 0.0;
        for (std::size_t f = Phys::spc_i; f < flux.size(); ++f) mass += flux[f];
        flux[Phys::rho_i] = mass;
    }
    const double phi = face_potential(left[Phys::pot_i], 1.0/left[Phys::rho_i],
        right[Phys::pot_i], 1.0/right[Phys::rho_i]);
    flux[Phys::pot_i] = flux[Phys::rho_i]*phi;
}

template<int D, class Physics, class Point, class Output>
void hll_point(const std::vector<double>& left, const std::vector<double>& right, int dim,
        const Point& point, const Point& grid_velocity, Output& result,
        double& am, double& ap, fallback_counts* counts,
        energy_flux energy = energy_flux::gas_plus_potential) {
    const method used = face_flux<D, Physics, Output, method::hll>(
        left, right, dim, point, grid_velocity[dim], result, am, ap, energy);
    if (used == method::exact && counts) ++counts->exact;
}

// Make one decision per physical face, shared by all its quadrature points.
template<int D, class Physics>
auto point_solver(bool use_hll, fallback_counts* counts, energy_flux energy = energy_flux::gas_plus_potential) {
    return [=](auto&... args) {
        if (use_hll) hll_point<D, Physics>(args..., counts, energy);
        else hllc_point<D, Physics>(args..., counts, energy);
    };
}

template<int D, int N, class Physics, int BW = OCTOTIGER_BW>
auto transverse_shock_faces(solver selected, const hydro::state_type& u) {
    using geo = cell_geometry<D,N,BW>;
    std::array<int,D> strides;
    std::copy_n(geo::H_DN, D, strides.begin());
    return [selected, sensor = shock_sensor<D,Physics>(u, strides)](int cell, int dim) {
        return selected == solver::hllc_shock && sensor(cell, dim);
    };
}

template<int D, int N, class Physics, class Flux>
timestep_t flux(solver selected, hydro_computer<D, N, Physics>& computer,
        const hydro::state_type& u, const hydro::recon_type<D>& q, Flux& f,
        hydro::x_type& x, safe_real omega, fallback_counts* counts = nullptr,
        energy_flux energy = energy_flux::gas_plus_potential) {
    if (selected == solver::legacy) return computer.flux(u, q, f, x, omega);
    const auto shock = transverse_shock_faces<D,N,Physics>(selected, u);
    const auto select = [&](int cell, int dim) { return point_solver<D,Physics>(shock(cell, dim), counts, energy); };
    return hydro::integrate_face_fluxes<D, N>(q, f, x, omega, computer.get_nf(), select);
}

} // namespace unitiger_riemann

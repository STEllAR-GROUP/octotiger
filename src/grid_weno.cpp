// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/grid.hpp"
#include "octotiger/unitiger/weno_prolongation.hpp"
#include "octotiger/unitiger/weno_face_packet.hpp"

#if !defined(HPX_COMPUTE_DEVICE_CODE)
namespace {

// Reconstruction identifies a face by the padded hydro cell on its positive
// side. Reflux and outflow accounting use the compact (INX+1)^3 face index.
using block_flux = std::vector<hydro_state_t<::hydro::field_type>>;
template<int BW>
struct compact_face_field {
    using geometry = cell_geometry<NDIM,INX,BW>;
    ::hydro::field_type& values;
    safe_real& operator[](int cell) const {
        const int i = cell / geometry::H_DNX;
        const int j = (cell % geometry::H_DNX) / geometry::H_DNY;
        const int k = cell % geometry::H_DNY;
        return values[findex(i-BW, j-BW, k-BW)];
    }
};
template<int BW>
struct compact_face_fields {
    hydro_state_t<::hydro::field_type>& fields;
    compact_face_field<BW> operator[](std::size_t field) const { return {fields[field]}; }
};
template<int BW>
struct compact_face_flux {
    block_flux& flux;
    compact_face_fields<BW> operator[](int dim) const { return {flux[dim]}; }
};

struct settings {
    unitiger_reconstruction::scheme reconstruction;
    unitiger_riemann::solver riemann;
    unitiger_reconstruction::simd_options simd;
};

const settings& weno_settings() {
    using namespace unitiger_reconstruction;
    static const settings config = [] {
        const auto& o = opts();
        const auto method = parse_scheme(o.hydro_reconstruction);
        auto solver = unitiger_riemann::solver::hllc;
        if (o.hydro_riemann == "legacy") solver = unitiger_riemann::solver::legacy;
        else if (o.hydro_riemann == "hllc-shock") solver = unitiger_riemann::solver::hllc_shock;
        return settings{method, solver, resolve_simd(method, o.hydro_simd_width, parse_layout(o.hydro_hllc_layout))};
    }();
    return config;
}

} // namespace

void grid::get_weno_family(int cell, double* children) const {
    configure_hydro_physics();
    static const auto method = unitiger_reconstruction::parse_scheme(opts().hydro_reconstruction);
    unitiger_reconstruction::prolong_family(method,U,cell,hydro_strides(),dx,
        {X[0][cell],X[1][cell],X[2][cell]},children);
}

template<int BW>
timestep_t grid::compute_weno_fluxes_for() {
    using namespace unitiger_reconstruction;
    using phys = physics<NDIM>;
    static_assert(NDIM == 3);
    static_assert(rho_i == phys::rho_i && egas_i == phys::egas_i && tau_i == phys::tau_i &&
                  pot_i == phys::pot_i && sx_i == phys::sx_i && lx_i == phys::lx_i && spc_i == phys::spc_i);

    const auto& config=weno_settings();
    compact_face_flux<BW> flux{F};
    // compute_dudt adds the potential flux divergence to the gas energy
    // during gravity coupling. Keep the two fluxes separate through reflux.
    return weno_stage_flux<NDIM,INX,phys,BW>(config.reconstruction, config.riemann, U, flux, X, omega,
        nullptr, nullptr, config.simd, unitiger_riemann::energy_flux::gas_only, true);

}

std::array<std::vector<real>,6> grid::get_weno_face_packets(unsigned mask) const {
    configure_hydro_physics();
    const auto& config=weno_settings();
    const auto& stride=hydro_strides();
    const double cell_size=X[0][stride[0]]-X[0][0];
    return unitiger_reconstruction::detail::owned_face_packets<physics<NDIM>,real>(
        config.reconstruction,config.riemann,config.simd,U,INX,stride,ghost_width(),cell_size,mask,true);
}

timestep_t grid::compute_weno_trace_fluxes(const std::array<std::vector<real>,6>& peer) {
    configure_hydro_physics();
    const auto& config=weno_settings();
    const bool midpoint=config.reconstruction==unitiger_reconstruction::scheme::weno1 ||
        config.reconstruction==unitiger_reconstruction::scheme::weno2;
    const auto size=U.size()*INX*INX*(midpoint ? 1 : 4);
    for (const auto& packet:peer) if (!packet.empty() && packet.size()!=size)
        throw std::invalid_argument("Invalid WENO face trace packet length");
    const auto compute=[&]<int BW>() {
        compact_face_flux<BW> flux{F};
        return unitiger_reconstruction::weno_stage_flux<NDIM,INX,physics<NDIM>,BW>(
            config.reconstruction,config.riemann,U,flux,X,omega,nullptr,nullptr,config.simd,
            unitiger_riemann::energy_flux::gas_only,true,peer);
    };
    switch (ghost_width()) {
        case 1: return compute.template operator()<1>();
        case 2: return compute.template operator()<2>();
        default: return compute.template operator()<3>();
    }
}

template timestep_t grid::compute_weno_fluxes_for<1>();
template timestep_t grid::compute_weno_fluxes_for<2>();
template timestep_t grid::compute_weno_fluxes_for<3>();
#endif

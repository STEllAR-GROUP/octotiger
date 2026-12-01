// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/grid.hpp"
#include "octotiger/unitiger/reconstruction_flux.hpp"

#if !defined(HPX_COMPUTE_DEVICE_CODE)
namespace {

// Reconstruction identifies a face by the padded hydro cell on its positive
// side. Reflux and outflow accounting use the compact (INX+1)^3 face index.
using block_flux = std::vector<hydro_state_t<std::vector<safe_real>>>;
struct compact_face_field {
    std::vector<safe_real>& values;
    safe_real& operator[](int cell) const {
        const int i = cell / H_DNX;
        const int j = (cell % H_DNX) / H_DNY;
        const int k = cell % H_DNY;
        return values[findex(i-H_BW, j-H_BW, k-H_BW)];
    }
};
struct compact_face_fields {
    hydro_state_t<std::vector<safe_real>>& fields;
    compact_face_field operator[](std::size_t field) const { return {fields[field]}; }
};
struct compact_face_flux {
    block_flux& flux;
    compact_face_fields operator[](int dim) const { return {flux[dim]}; }
};

} // namespace

timestep_t grid::compute_weno_fluxes() {
    using namespace unitiger_reconstruction;
    using phys = physics<NDIM>;
    static_assert(NDIM == 3 && H_BW == cell_geometry<NDIM,INX>::H_BW);
    static_assert(rho_i == phys::rho_i && egas_i == phys::egas_i && tau_i == phys::tau_i &&
                  pot_i == phys::pot_i && sx_i == phys::sx_i && lx_i == phys::lx_i && spc_i == phys::spc_i);

    // The solver options, including any restored from a checkpoint, are
    // finalized before the first block advances on this locality.
    struct settings {
        scheme reconstruction;
        unitiger_riemann::solver riemann;
        simd_options simd;
        int species;
    };
    static const settings config = [] {
        const auto& o = opts();
        const auto method = parse_scheme(o.hydro_reconstruction);
        auto solver = unitiger_riemann::solver::hllc;
        if (o.hydro_riemann == "legacy") solver = unitiger_riemann::solver::legacy;
        else if (o.hydro_riemann == "hllc-shock") solver = unitiger_riemann::solver::hllc_shock;
        return settings{method, solver, resolve_simd(method, o.hydro_simd_width, parse_layout(o.hydro_hllc_layout)),
                        static_cast<int>(o.n_species)};
    }();
    compact_face_flux flux{F};
    // compute_dudt adds the potential flux divergence to the gas energy
    // during gravity coupling. Keep the two fluxes separate through reflux.
    timestep_t timestep = stage_flux<NDIM,INX,phys>(config.reconstruction, config.riemann, hydro, U, flux, X, omega,
        nullptr, nullptr, config.simd, unitiger_riemann::energy_flux::gas_only);

    // Octo-Tiger evolves the sum of its species as the conserved mass.
    for (int dim = 0; dim < NDIM; ++dim) {
        for (int i = 0; i < INX+(dim == 0); ++i) for (int j = 0; j < INX+(dim == 1); ++j) {
            const int first = findex(i,j,0);
            const int length = INX+(dim == 2);
            auto* mass = F[dim][rho_i].data()+first;
            std::copy_n(F[dim][spc_i].data()+first, length, mass);
            for (int s = 1; s < config.species; ++s) {
                const auto* species = F[dim][spc_i+s].data()+first;
                for (int k = 0; k < length; ++k) mass[k] += species[k];
            }
        }
    }
    return timestep;
}
#endif

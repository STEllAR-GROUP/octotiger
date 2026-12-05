// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/ppm4_cpu.hpp"
#include "octotiger/unitiger/ppm4_block.hpp"

timestep_t launch_ppm4_cpu(const hydro::state_type& u, const hydro::x_type& x, double omega,
        std::vector<hydro_state_t<std::vector<safe_real>>>& flux) {
    timestep_t step{};
    octotiger::ppm4::block_flux<INX,H_BW,physics<NDIM>>(u,x,omega,flux,step);
    return step;
}

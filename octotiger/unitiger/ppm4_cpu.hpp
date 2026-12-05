// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/hydro_impl/hydro_kernel_interface.hpp"

timestep_t launch_ppm4_cpu(const hydro::state_type& u, const hydro::x_type& x, double omega,
        std::vector<hydro_state_t<std::vector<safe_real>>>& flux, interaction_host_kernel_type host_type);

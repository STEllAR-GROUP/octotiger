// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/grid.hpp"

timestep_t launch_ppm4_cuda(const hydro::state_type& u, const hydro::x_type& x,
    double omega, std::size_t device_id, std::vector<hydro_state_t<std::vector<safe_real>>>& flux);

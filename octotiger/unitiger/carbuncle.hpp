// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/reconstruction_scheme.hpp"
#include "octotiger/unitiger/riemann_solver.hpp"
#include "octotiger/unitiger/time_integrator.hpp"

namespace unitiger_carbuncle {

constexpr int grid_size = 16;
constexpr double mach = 8.0;
constexpr double dx = 1.0/grid_size;
constexpr double default_seed = 1e-3;

// Upstream sound speed is one. Follow the flow across three box lengths.
constexpr double default_stop_time = 3*grid_size*dx/mach;

struct amplitudes {
    double density;          // Alternating row amplitude / upstream-to-downstream density jump.
    double transverse_speed; // Maximum transverse speed / upstream normal speed.
};

amplitudes run(unitiger_reconstruction::scheme reconstruction, unitiger_riemann::solver riemann,
    unitiger_time::integrator integrator, double stop_time, int axis, double seed,
    bool write_output, bool create = false, bool compare = false);

} // namespace unitiger_carbuncle

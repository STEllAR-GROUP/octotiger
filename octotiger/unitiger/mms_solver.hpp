// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#pragma once

#include "octotiger/unitiger/reconstruction_scheme.hpp"
#include "octotiger/unitiger/riemann_solver.hpp"
#include "octotiger/unitiger/time_integrator.hpp"
#include "octotiger/unitiger/convergence_norms.hpp"

#include <array>

namespace unitiger_mms {

using unitiger_convergence::error_norms;

struct grid_result {
    int n, steps;
    double final_time;
    // Single-thread wall time for time stepping, including forcing and ghost fills.
    double seconds;
    // Subtotal for reconstruction and the Riemann flux computation.
    double hydro_seconds;
    // Density, momentum x/y/z, momentum vector, and total gas energy. L1 and L2
    // are volume integrals (L2 takes the square root); relative norms divide by
    // the corresponding exact norm. Vector norms use the pointwise Euclidean norm.
    std::array<error_norms, 6> errors;
    unitiger_riemann::fallback_counts fallbacks;
};

// The 8^3 run takes 48 untrimmed CFL steps. Pass its final_time to finer grids.
grid_result run_grid(int n, double final_time, unitiger_riemann::solver selected,
        unitiger_reconstruction::scheme reconstruction, unitiger_time::integrator integrator = unitiger_time::integrator::rk3);

} // namespace unitiger_mms

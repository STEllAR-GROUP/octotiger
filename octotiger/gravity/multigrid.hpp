// Copyright (c) 2026 Dominic Marcello
// Distributed under the Boost Software License, Version 1.0.

#pragma once

#include <mpi.h>

#include <array>
#include <functional>

namespace octotiger::multigrid {

struct cell {
    double x, y, z;  // Physical cell center
    double dx;
};

struct problem {
    // Cell-averaged mass density, finite and nonnegative.
    std::function<double(const cell&)> density;

    // Return true to include the candidate child at its level and integer block
    // coordinates. An empty callback requests uniform refinement to max_level.
    std::function<bool(int level, std::array<int, 3> block)> refine;

    // Optional Dirichlet potential sampled at physical ghost-cell centers.
    // The default is isolated gravity using the source multipoles through l=8.
    std::function<double(double x, double y, double z)> boundary_potential;
};

struct solve_options {
    // The root covers [-half_width, half_width]^3.
    double half_width = 1.0;
    double gravitational_constant = 1.0;
    int max_level = 0;
    int max_cycles = 1000;
    double relative_tolerance = 1.0e-10;
    double absolute_tolerance = 1.0e-12;
};

struct solve_result {
    int cycles;
    // Integral of |Laplacian(phi) - 4*pi*G*rho| over the composite mesh.
    double residual;
    bool converged;
};

// Receives each uncovered cell once, on its owning rank, after the final cycle.
// The acceleration is the cell-centered average of the two face accelerations
// in each direction, including the flux match at refinement boundaries.
using cell_visitor = std::function<void(const cell&, double potential,
    const std::array<double, 3>& acceleration)>;

// Collective on comm. Call between MPI_Init and MPI_Finalize, with identical
// options and refinement/boundary modes on all ranks. One solve may be active
// per process. An input callback failure is reported on all ranks.
// The stopping threshold is max(absolute_tolerance, relative_tolerance *
// integral(4*pi*G*rho)). A cycle-limit return includes the last iterate.
solve_result solve(MPI_Comm comm, const solve_options& options, const problem& input,
    const cell_visitor& visit = {});

} // namespace octotiger::multigrid

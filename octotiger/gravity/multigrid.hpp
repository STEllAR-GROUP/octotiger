// Copyright (c) 2026 Dominic Marcello
// Distributed under the Boost Software License, Version 1.0.

#pragma once

#include "octotiger/gravity/multigrid_options.hpp"
#include "octotiger/gravity/multigrid_result.hpp"

#include <mpi.h>

#include <array>
#include <functional>

namespace octotiger::multigrid {

struct cell {
    double x, y, z;  // Physical cell center
    double dx;
};

struct problem {
    // Cell-averaged mass density, finite and nonnegative unless signed_source is enabled.
    std::function<double(const cell&)> density;

    // Return true to include the candidate child at its level and integer block
    // coordinates. An empty callback requests uniform refinement to max_level.
    std::function<bool(int level, std::array<int, 3> block)> refine;

    // Optional spatial Dirichlet potential. H&M integrates this function over
    // each ghost cell. Point-potential methods sample ghost-cell centers. The
    // fourth-order stencil samples two layers.
    // An empty callback uses isolated gravity with boundary_multipole_degree.
    std::function<double(double x, double y, double z)> boundary_potential;
    // Physical face center and width, face 2*axis+side, and integral of
    // outward gravitational acceleration over this uncovered face.
    std::function<void(const cell&, int, double)> boundary_flux;
};

// Receives each uncovered cell once, on its owning rank, after the final cycle.
// Order two averages adjacent face accelerations. Order four uses the
// fourth-order centered negative gradient. The H&M potential and acceleration
// are both cell-volume averages.
using cell_visitor = std::function<void(const cell&, double potential,
    const std::array<double, 3>& acceleration)>;

// Collective on comm. Call between MPI_Init and MPI_Finalize, with identical
// options and refinement/boundary modes on all ranks. One solve may be active
// per process. An input callback failure is reported on all ranks.
// The stopping threshold is max(absolute_tolerance, relative_tolerance *
// integral(4*pi*G*abs(rho))). A cycle-limit return includes the last iterate.
solve_result solve(MPI_Comm comm, const solve_options& options, const problem& input,
    const cell_visitor& visit = {});

} // namespace octotiger::multigrid

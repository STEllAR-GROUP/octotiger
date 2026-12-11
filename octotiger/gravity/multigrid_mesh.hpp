// Copyright (c) 2026 Dominic Marcello
// Distributed under the Boost Software License, Version 1.0.

#pragma once

#include "octotiger/gravity/multigrid.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace octotiger::multigrid {

struct mesh_block {
    std::int64_t position; // Global zero-based Morton preorder, including refined nodes.
    bool refined;          // A refined node has all eight children, in x/y/z bit order.
};

struct mesh_fields {
    std::function<double(std::size_t, int, int, int)> density;
    std::function<void(std::size_t, int, int, int, double, const std::array<double, 3>&)> store;
    // Optional H&M stage output. Return writable (N+6)^3 doubles for this
    // local leaf, k fastest. Includes three halo layers in all directions.
    std::function<double*(std::size_t)> stage_potential{};
    // Optional physical Dirichlet reference, evaluated at points. H&M
    // integrates it over each ghost volume. Empty selects isolated gravity.
    std::function<double(double,double,double)> boundary_potential{};
};

// Collective isolated-gravity solve on a supplied, 2:1-balanced octree. Each rank
// supplies its contiguous segment in ascending global preorder. Empty segments
// and arbitrary rank ordering are supported. The mesh determines the depth.
// Density and store take the index in this rank's input vector followed by
// zero-based interior cell coordinates. Density must be finite, and nonnegative unless signed_source is enabled.
// On convergence store receives the potential and the cell-centered acceleration
// for each local leaf cell. An empty store callback discards the output.
class mesh_solver {
public:
    // Construction, each solve, and destruction are collective. Keep one active
    // hierarchy per process. The solver copies the callbacks and options, then
    // reads fresh densities on every solve. The supplied preorder may be released
    // after construction. Rebuild the solver after refinement or redistribution.
    mesh_solver(MPI_Comm comm, const solve_options& options,
        const std::vector<mesh_block>& preorder_local, const mesh_fields& fields);
    ~mesh_solver();
    mesh_solver(const mesh_solver&) = delete;
    mesh_solver& operator=(const mesh_solver&) = delete;

    solve_result solve();

private:
    struct implementation;
    std::unique_ptr<implementation> impl_;
};

// Convenience wrapper that builds, solves, and releases the supplied mesh.
solve_result solve_mesh(MPI_Comm comm, const solve_options& options,
    const std::vector<mesh_block>& preorder_local, const mesh_fields& fields);

} // namespace octotiger::multigrid

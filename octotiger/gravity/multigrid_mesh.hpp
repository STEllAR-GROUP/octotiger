// Copyright (c) 2026 Dominic Marcello
// Distributed under the Boost Software License, Version 1.0.

#pragma once

#include "octotiger/gravity/multigrid.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace octotiger::multigrid {

struct mesh_block {
    std::int64_t position; // Global zero-based Morton preorder, including refined nodes.
    bool refined;          // A refined node has all eight children, in x/y/z bit order.
};

struct mesh_fields {
    std::function<double(std::size_t, int, int, int)> density;
    std::function<void(std::size_t, int, int, int, double, const std::array<double, 3>&)> store;
};

// Collective isolated-gravity solve on a supplied, 2:1-balanced octree. Each rank
// supplies its contiguous segment in ascending global preorder. Empty segments
// and arbitrary rank ordering are supported. The mesh determines the depth.
// Density and store take the index in this rank's input vector followed by
// zero-based interior cell coordinates. Density must be finite and nonnegative.
// On convergence store receives the potential and the cell-centered acceleration
// for each local leaf cell. An empty store callback discards the output.
solve_result solve_mesh(MPI_Comm comm, const solve_options& options,
    const std::vector<mesh_block>& preorder_local, const mesh_fields& fields);

} // namespace octotiger::multigrid

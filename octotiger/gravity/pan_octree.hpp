// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/gravity/multigrid_mesh.hpp"
#include <array>
#include <vector>

class grid;

namespace octotiger::pan_dg {

struct octree_result {
    multigrid::solve_result gravity;
    double elapsed_time;
    double last_dt;
};

// Collective on the node multigrid communicator. All three vectors have the
// same local preorder; only leaves have nonnull grid pointers. A zero-step call
// initializes or restores the modal state and publishes the initial gravity.
octree_result advance_octree(MPI_Comm, const std::vector<multigrid::mesh_block>&,
    const std::vector<grid*>&, const std::vector<std::array<int,3>>&,
    const std::vector<int>& levels, int level, int steps, double time);

} // namespace octotiger::pan_dg

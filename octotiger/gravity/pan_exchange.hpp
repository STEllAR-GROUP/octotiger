// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/gravity/multigrid_mesh.hpp"
#include "octotiger/unitiger/pan_dg_octree_rhs.hpp"
#include <memory>

namespace octotiger::pan_dg {
// Collective on the same communicator as the node multigrid solve. The
// topology and halo addresses stay fixed for this batch of timesteps.
class pan_exchange {
public:
    pan_exchange(MPI_Comm, const std::vector<multigrid::mesh_block>&,
        const std::vector<std::array<int,3>>& locations, int level, int n,
        const std::vector<int>& levels = {});
    int level(std::size_t node) const;
    std::pair<int,int> owner_level_at(const std::array<int,3>& fine_block) const;
    ~pan_exchange();
    pan_exchange(const pan_exchange&) = delete;
    pan_exchange& operator=(const pan_exchange&) = delete;
    // [0,8) and [8,10) fill the hydro traces. Single slots 6 and 7
    // use independent storage for LDG. Only upper faces need gradient traces.
    void fill(std::vector<octree_rhs_input>& local, int first_slot, int end_slot, bool omit_reference=false);
    // Pack the five complete modal fields on each neighboring layer into the
    // hydro ghost storage, for derivative jumps in the oscillation filter.
    void fill_oe(std::vector<octree_rhs_input>& local);
    void fill_means(std::vector<octree_rhs_input>& local);
    // Face-adjacent gas-energy maxima for the dual-energy synchronization.
    void fill_energy_max(std::vector<octree_rhs_input>& local);
    void prepare_fv(std::vector<octree_rhs_input>& local,bool omit_reference=false,bool dual_energy=false);
private:
    struct implementation;
    std::unique_ptr<implementation> impl_;
};
}

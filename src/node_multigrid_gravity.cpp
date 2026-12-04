// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/gravity/multigrid_mesh.hpp"
#include "octotiger/gravity/node_multigrid_mpi.hpp"
#include "octotiger/node_registry.hpp"
#include "octotiger/physcon.hpp"

#include <hpx/include/actions.hpp>
#include <hpx/include/async.hpp>
#include <hpx/include/lcos.hpp>
#include <hpx/include/run_as.hpp>
#include <hpx/modules/synchronization.hpp>

#include <algorithm>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace octotiger::multigrid {

solve_result solve_local_grid(unsigned locality_count) {
    const auto comm = node_multigrid_communicator(locality_count);
    std::vector<std::shared_ptr<node_server>> nodes;
    std::vector<mesh_block> blocks;
    std::exception_ptr input_error;
    try {
        // form_tree registers exactly the locally owned blocks. The caller holds
        // the tree quiescent, as it does for a distributed grid output.
        nodes.reserve(node_registry::size());
        for (auto it = node_registry::begin(); it != node_registry::end(); ++it)
            nodes.push_back(it->second.get_ptr().get());
        std::sort(nodes.begin(), nodes.end(), [](const auto& a, const auto& b) {
            return a->get_position() < b->get_position();
        });
        blocks.reserve(nodes.size());
        for (const auto& node : nodes)
            blocks.push_back({node->get_position(), node->refined()});
    } catch (...) {
        input_error = std::current_exception();
    }

    // Leave HPX workers available for parcel delivery while MPI waits on peers.
    return hpx::threads::run_as_os_thread([&] {
        int failed = input_error ? 1 : 0;
        if (locality_count > 1)
            MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, comm);
        if (failed) {
            if (input_error) std::rethrow_exception(input_error);
            throw std::runtime_error("Could not access multigrid nodes on another locality");
        }
        solve_options parameters;
        parameters.half_width = grid::get_scaling_factor();
        parameters.gravitational_constant = grid_gravity_constant();
        // Density and G can span very different code units between checkpoints.
        parameters.absolute_tolerance = 0.0;
        mesh_fields fields;
        fields.density = [&](std::size_t n, int i, int j, int k) {
            return nodes[n]->get_hydro_grid().get_density(i, j, k);
        };
        fields.store = [&](std::size_t n, int i, int j, int k, double phi,
                           const std::array<double, 3>& g) {
            nodes[n]->get_hydro_grid().set_gravity_cell(i, j, k, phi, g);
        };
        return solve_mesh(comm, parameters, blocks, fields);
    }).get();
}

void solve_remote_grid(unsigned locality_count) {
    solve_local_grid(locality_count);
}

} // namespace octotiger::multigrid

HPX_PLAIN_ACTION(octotiger::multigrid::solve_remote_grid, multigrid_remote_action);
using solve_multigrid_gravity_action_type = node_server::solve_multigrid_gravity_action;
HPX_REGISTER_ACTION(solve_multigrid_gravity_action_type);

future<octotiger::multigrid::solve_result> node_client::solve_multigrid_gravity() const {
    return hpx::async<node_server::solve_multigrid_gravity_action>(get_unmanaged_gid());
}

octotiger::multigrid::solve_result node_server::solve_multigrid_gravity() {
    if (my_location.level() != 0 || me.empty())
        throw std::logic_error("Multigrid gravity requires the root of a formed node tree");
    // All participants must enter collectives for the same invocation.
    static hpx::mutex solve_mutex;
    std::lock_guard<hpx::mutex> lock(solve_mutex);
    const auto& localities = options::all_localities;
    if (localities.empty())
        throw std::logic_error("The node multigrid locality list is empty");
    const auto count = static_cast<unsigned>(localities.size());
    const auto here = hpx::find_here();
    std::vector<future<void>> peers;
    peers.reserve(count - 1);
    for (const auto& loc : localities)
        if (loc != here)
            peers.push_back(hpx::async<multigrid_remote_action>(loc, count));
    auto local = hpx::async(hpx::launch::async, octotiger::multigrid::solve_local_grid, count);
    hpx::wait_all(peers);
    auto result = local.get();
    for (auto& peer : peers) peer.get();
    return result;
}

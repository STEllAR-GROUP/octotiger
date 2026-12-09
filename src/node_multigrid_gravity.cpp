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
#include <hpx/synchronization/barrier.hpp>

#include <algorithm>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <vector>

octotiger::multigrid::solve_result node_server::local_multigrid(unsigned locality_count, integer steps) {
    using namespace octotiger::multigrid;
    const auto comm = node_multigrid_communicator(locality_count);
    std::vector<std::shared_ptr<node_server>> nodes;
    std::vector<mesh_block> blocks;
    std::exception_ptr input_error;
    try {
        // Regrids occur between batches. Pin the local blocks in Morton order once.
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

    std::optional<mesh_solver> solver;
    // Release the communicator on the I/O pool as soon as the last
    // solve finishes, before a single-worker locality resumes hydro exchanges.
    auto solve = [&](bool last) {
        try {
            auto result = solver->solve();
            if (last || !result.converged) solver.reset();
            return result;
        } catch (...) {
            solver.reset();
            throw;
        }
    };
    const bool split_radiation = steps > 0 && opts().radiation;
    bool any_empty_rank = false;
    auto result = hpx::threads::run_as_os_thread([&] {
        int flags[] = {input_error ? 1 : 0, nodes.empty() ? 1 : 0};
        if (locality_count > 1)
            MPI_Allreduce(MPI_IN_PLACE, flags, split_radiation ? 2 : 1, MPI_INT, MPI_MAX, comm);
        any_empty_rank = flags[1] != 0;
        if (flags[0]) {
            if (input_error) std::rethrow_exception(input_error);
            throw std::runtime_error("Could not access multigrid nodes on another locality");
        }
        solve_options parameters;
        parameters.half_width = grid::get_scaling_factor();
        parameters.gravitational_constant = grid_gravity_constant();
        parameters.boundary_multipole_degree = opts().boundary_multipole_degree;
        parameters.spatial_order = opts().multigrid_order;
        parameters.hanawa_mullen = opts().gravity_backend == gravity_solver::hanawa_mullen;
        parameters.cuda = opts().multigrid_cuda;
        // Density and G can span very different code units between checkpoints.
        parameters.absolute_tolerance = 0.0;
        mesh_fields fields;
        if (parameters.hanawa_mullen)
            fields.stage_potential = [&](std::size_t n) {
                return nodes[n]->get_hydro_grid().allocate_hanawa_potential();
            };
        fields.density = [&](std::size_t n, int i, int j, int k) {
            return nodes[n]->get_hydro_grid().get_density(i, j, k);
        };
        fields.store = [&nodes, update_rho_phi = opts().use_multigrid_gravity()](
                std::size_t n, int i, int j, int k, double phi, const std::array<double, 3>& g) {
            nodes[n]->get_hydro_grid().set_gravity_cell(i, j, k, phi, g, update_rho_phi);
        };
        solver.emplace(comm, parameters, blocks, fields);
        std::vector<mesh_block>().swap(blocks);
        return solve(steps == 0);
    }).get();

    if (steps == 0) return result;
    if (!result.converged)
        throw std::runtime_error("Initial multigrid hydro potential did not converge");

    // Nodes publish their stage densities together. Ranks without local nodes
    // also enter the driver loop and participate in every MPI solve.
    hpx::barrier<> density_ready(nodes.size() + 1), gravity_ready(nodes.size() + 1);
    std::exception_ptr stage_error;
    std::optional<hpx::barrier<>> halo_readers;
    gravity_stage synchronize;
    if (opts().optimize_local_communication && nodes.size() > 1) {
        // A local leaf can load directly from its parent or a same-level node.
        // Keep all sources stable until even the last local reader is done.
        halo_readers.emplace(nodes.size());
        synchronize.wait_for_readers = [&] { halo_readers->arrive_and_wait(); };
    }
    bool local_interval_complete = false;
    synchronize.solve = [&](const node_server* node, bool interval_complete) {
        // The timestep reduction gives all blocks the same substep. One block
        // per locality publishes its endpoint before entering the barrier.
        if (split_radiation && node == nodes.front().get())
            local_interval_complete = interval_complete;
        (void) density_ready.arrive();
        gravity_ready.arrive_and_wait();
        if (stage_error) throw gravity_stage::cancelled{};
    };
    std::vector<future<real>> hydro;
    hydro.reserve(nodes.size());
    for (auto& node : nodes) {
        node->grid_ptr->set_coordinates();
        hydro.push_back(node->local_step(steps, &synchronize));
    }
    const int stages = opts().hydro_rk_stages();
    integer completed = 0;
    while (completed < steps && !stage_error) {
        for (int rk = 0; rk < stages; ++rk) {
            density_ready.arrive_and_wait();
            try {
                // The MPI cycle can block while HPX workers service hydro parcels.
                result = hpx::threads::run_as_os_thread([&] {
                    if (rk + 1 == stages) {
                        int interval_complete = !split_radiation || local_interval_complete;
                        // An empty rank participates in gravity but has no hydro
                        // timestep of its own. Share the endpoint only in that case.
                        if (split_radiation && any_empty_rank && locality_count > 1)
                            MPI_Allreduce(MPI_IN_PLACE, &interval_complete, 1, MPI_INT, MPI_MAX, comm);
                        completed += interval_complete;
                    }
                    return solve(completed == steps);
                }).get();
                if (!result.converged)
                    throw std::runtime_error("Multigrid hydro stage did not converge");
            } catch (...) {
                stage_error = std::current_exception();
            }
            gravity_ready.arrive_and_wait();
            if (stage_error) break;
        }
    }
    hpx::wait_all_nothrow(hydro);
    if (stage_error) std::rethrow_exception(stage_error);
    for (auto& f : hydro) f.get();
    return result;
}

void run_remote_multigrid(unsigned locality_count, integer steps) {
    node_server::local_multigrid(locality_count, steps);
}

HPX_PLAIN_ACTION(run_remote_multigrid, multigrid_remote_action);
using solve_multigrid_gravity_action_type = node_server::solve_multigrid_gravity_action;
HPX_REGISTER_ACTION(solve_multigrid_gravity_action_type);

future<octotiger::multigrid::solve_result> node_client::solve_multigrid_gravity() const {
    return hpx::async<node_server::solve_multigrid_gravity_action>(get_unmanaged_gid());
}

octotiger::multigrid::solve_result node_server::solve_multigrid_gravity() {
    return run_multigrid(0);
}

octotiger::multigrid::solve_result node_server::run_multigrid(integer steps) {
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
            peers.push_back(hpx::async<multigrid_remote_action>(loc, count, steps));
    auto local = hpx::async(hpx::launch::async, &node_server::local_multigrid, count, steps);
    hpx::wait_all_nothrow(peers);
    auto result = local.get();
    for (auto& peer : peers) peer.get();
    return result;
}

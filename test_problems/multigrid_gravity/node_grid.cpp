// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/gravity/node_multigrid_mpi.hpp"
#include "octotiger/gravity/multigrid.hpp"
#include "octotiger/node_registry.hpp"
#include "octotiger/physcon.hpp"
#include "octotiger/problem.hpp"
#include "octotiger/unitiger/physics_impl.hpp"

#include <hpx/hpx_init.hpp>
#include <hpx/include/actions.hpp>
#include <hpx/include/async.hpp>
#include <hpx/include/components.hpp>
#include <hpx/runtime_distributed/find_all_localities.hpp>
#include <hpx/serialization/array.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

void check_coupled_step(const node_client& root, const std::vector<hpx::id_type>& localities);

namespace {

constexpr int width = 2 * INX;
constexpr double half_width = 1.25;
constexpr double spacing = 2 * half_width / width;
constexpr double cell_volume = spacing * spacing * spacing;
constexpr double grav_constant = 1.75;
constexpr double particle_mass = 2.5;
constexpr double four_pi = 12.56637061435917295385;
// Off-axis, in a leaf owned by the second locality in the two-locality run.
constexpr std::array<int, 3> source = {INX + 1, INX / 2 - 1, INX + INX / 2};

int index(int i, int j, int k) {
    return (i * width + j) * width + k;
}

void configure_fixture() {
    options::all_localities = hpx::find_all_localities();
    opts().problem = NONE;
    opts().hydro = false;
    opts().gravity = false;
    opts().code_to_g = 2.e9;
    opts().code_to_cm = 5.;
    opts().code_to_s = 0.25;
    opts().radiation = false;
    opts().optimize_local_communication = true;
    opts().cfl = 0.5;
    opts().xscale = half_width;
    opts().min_level = opts().max_level = 1;
    opts().n_species = 1;
    physics<NDIM>::set_n_species(1);
    physics<NDIM>::update_n_field();
    opts().n_fields = physics<NDIM>::field_count();
    physcon().G = grav_constant;
    grid::set_scaling_factor(half_width);
    grid::set_min_level(1);
    grid::set_max_level(1);
    grid::static_init();
    set_problem([](real, real, real, real) { return std::vector<real>(opts().n_fields, 0); });
}

template<class F>
void visit_local_blocks(F&& visit) {
    for (auto it = node_registry::begin(); it != node_registry::end(); ++it) {
        auto node = it->second.get_ptr().get();
        visit(it->first, node->get_hydro_grid());
    }
}

double expected_density(const node_location& location, int i, int j, int k) {
    // Nonzero decoys expose accidental reads from parent cells or hydro halos.
    if (location.level() == 0 || i < 0 || j < 0 || k < 0 || i >= INX || j >= INX || k >= INX) {
        return 37.;
    }
    return (INX * location[0] + i == source[0] && INX * location[1] + j == source[1] &&
            INX * location[2] + k == source[2]) ? particle_mass / cell_volume : 0.;
}

void check_or_seed_hydro(bool seed) {
    visit_local_blocks([&](const node_location& location, grid& block) {
        for (int f = 0; f < opts().n_fields; ++f) {
            auto& field = block.get_field(f);
            for (int i = 0; i < H_NX; ++i) {
                for (int j = 0; j < H_NX; ++j) {
                    for (int k = 0; k < H_NX; ++k) {
                        const double value = f == rho_i ?
                            expected_density(location, i - H_BW, j - H_BW, k - H_BW) : 10. + f;
                        auto& actual = field[hindex(i, j, k)];
                        if (seed) {
                            actual = value;
                        } else if (actual != value) {
                            throw std::runtime_error("Node gravity changed a native hydro field");
                        }
                    }
                }
            }
        }
    });
}

void prepare_gravity_enabled_leaves() {
    opts().gravity = true;
    check_or_seed_hydro(true);
}

template<class F>
void visit_leaf_cells(F&& visit) {
    visit_local_blocks([&](const node_location& location, grid& block) {
        if (location.level() != 1) return;
        for (int i = 0; i < INX; ++i) {
            for (int j = 0; j < INX; ++j) {
                for (int k = 0; k < INX; ++k) {
                    visit(INX * location[0] + i, INX * location[1] + j,
                        INX * location[2] + k, block.get_gravity_cell(i, j, k));
                }
            }
        }
    });
}

std::array<double, 3> inspect_solution() {
    // Only potential must cross locality boundaries for the independent stencil.
    std::vector<double> phi(width * width * width, 0.);
    int cells = 0;
    visit_leaf_cells([&](int i, int j, int k, const auto& gravity) {
        phi[index(i, j, k)] = gravity[phi_i];
        ++cells;
    });
    int ranks;
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    if (ranks > 1) {
        MPI_Allreduce(MPI_IN_PLACE, phi.data(), static_cast<int>(phi.size()), MPI_DOUBLE,
            MPI_SUM, MPI_COMM_WORLD);
    }
    check_or_seed_hydro(false);
    auto sample = [&](int i, int j, int k) {
        if (i >= 0 && j >= 0 && k >= 0 && i < width && j < width && k < width) {
            return phi[index(i, j, k)];
        }
        // All multipoles above l=0 vanish about this single cell's center.
        const double x = (i - source[0]) * spacing, y = (j - source[1]) * spacing,
                     z = (k - source[2]) * spacing;
        return -grav_constant * particle_mass / std::sqrt(x*x + y*y + z*z);
    };
    double residual = 0, force_error = 0;
    visit_leaf_cells([&](int i, int j, int k, const auto& gravity) {
        const double lower[] = {sample(i-1,j,k), sample(i,j-1,k), sample(i,j,k-1)};
        const double upper[] = {sample(i+1,j,k), sample(i,j+1,k), sample(i,j,k+1)};
        double laplacian = -6 * gravity[phi_i];
        for (int d = 0; d < 3; ++d) {
            const double force = gravity[gx_i + d];
            if (!std::isfinite(force)) throw std::runtime_error("Nonfinite native acceleration");
            force_error = std::max(force_error, std::abs(force - (lower[d]-upper[d])/(2*spacing)));
            laplacian += lower[d] + upper[d];
        }
        const double strength = (i == source[0] && j == source[1] && k == source[2])
            ? four_pi * grav_constant * particle_mass : 0.;
        residual += std::abs(laplacian * spacing - strength);
    });
    return {static_cast<double>(cells), residual, force_error};
}

} // namespace

HPX_PLAIN_ACTION(configure_fixture, configure_node_grid_fixture_action);
HPX_PLAIN_ACTION(prepare_gravity_enabled_leaves, seed_node_grid_fixture_action);
HPX_PLAIN_ACTION(inspect_solution, inspect_node_grid_fixture_action);

int hpx_main() {
    int status = 0;
    try {
        const auto localities = hpx::find_all_localities();
        int ranks;
        MPI_Comm_size(MPI_COMM_WORLD, &ranks);
        if (static_cast<int>(localities.size()) != ranks) {
            throw std::runtime_error("Expected one HPX locality per MPI rank");
        }
        for (const auto& locality : localities) {
            hpx::async<configure_node_grid_fixture_action>(locality).get();
        }

        node_client root(hpx::new_<node_server>(hpx::find_here()).get());
        auto server = root.get_ptr().get();
        server->form_tree(root.get_unmanaged_gid());
        // Only the console owns a block before refinement.
        check_or_seed_hydro(true);
        const auto root_only = root.solve_multigrid_gravity().get();
        const auto& block = server->get_hydro_grid();
        const auto corner = block.get_gravity_cell(0, 0, 0);
        const double h = block.get_dx();
        // At a low face, the centered force gives phi_minus = phi_plus + 2*h*g.
        const double forward_sum = block.get_gravity_cell(1,0,0)[phi_i] +
            block.get_gravity_cell(0,1,0)[phi_i] + block.get_gravity_cell(0,0,1)[phi_i];
        const double laplacian = 2 * (forward_sum - 3*corner[phi_i] +
            h*(corner[gx_i] + corner[gy_i] + corner[gz_i])) / (h*h);
        // In these grid units, one unit of G is 5^3 / (2.e9 * 0.25^2) = 1.e-6 cgs.
        constexpr double snapshot_G = 0.0667259;
        const double expected = four_pi * snapshot_G * block.get_density(0, 0, 0);
        if (!root_only.converged || !std::isfinite(corner[phi_i]) || corner[phi_i] >= 0. ||
                !(std::abs(laplacian - expected) < 1.e-7 * expected)) {
            throw std::runtime_error("Root-only gravity in hydro snapshot units failed");
        }
        check_or_seed_hydro(false);

        // Use the native regrid phases without the FMM solve invoked by regrid().
        server->check_for_refinement(0., -1.);
        const auto count = server->regrid_gather(false);
        if (count.leaf != 8 || count.total != 9) throw std::runtime_error("Expected eight leaves");
        server->regrid_scatter(0, count.total);
        server->form_tree(root.get_unmanaged_gid());
        for (const auto& locality : localities) {
            hpx::async<seed_node_grid_fixture_action>(locality).get();
        }

        const auto result = root.solve_multigrid_gravity().get();
        if (!result.converged) throw std::runtime_error("Node multigrid solve did not converge");

        std::vector<hpx::future<std::array<double, 3>>> checks;
        for (const auto& locality : localities) {
            checks.push_back(hpx::async<inspect_node_grid_fixture_action>(locality));
        }
        double residual = 0, force_error = 0;
        int cell_count = 0;
        for (auto& check : checks) {
            const auto errors = check.get();
            if (errors[0] == 0) throw std::runtime_error("Expected real leaf cells on each locality");
            cell_count += static_cast<int>(errors[0]);
            residual += errors[1];
            force_error = std::max(force_error, errors[2]);
        }
        std::cout << cell_count << " native cells, Poisson L1 residual " << residual
                  << ", maximum acceleration error " << force_error << '\n';
        const double source_norm = four_pi * grav_constant * particle_mass;
        if (cell_count != width * width * width || !(residual < 2.e-9 * source_norm) ||
                !(force_error < 2.e-10 * grav_constant * particle_mass / (spacing*spacing))) {
            throw std::runtime_error("Native node gravity field failed the discrete point-source check");
        }
        check_coupled_step(root, localities);
        node_registry::clear();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        status = 1;
    }
    hpx::finalize();
    return status;
}

int main(int argc, char** argv) {
    octotiger::multigrid::node_mpi_environment mpi(argc, argv);
    hpx::init_params parameters;
    parameters.cfg = {"hpx.os_threads=2"};
    return hpx::init(argc, argv, parameters);
}

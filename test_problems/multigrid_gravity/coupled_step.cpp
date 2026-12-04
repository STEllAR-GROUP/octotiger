// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/node_registry.hpp"

#include <hpx/include/actions.hpp>
#include <hpx/include/async.hpp>
#include <hpx/serialization/array.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {

constexpr double dt = 0.002;
constexpr int steps = 2;
constexpr int middle = INX / 2;
constexpr std::array<int, 5> checked_fields = {rho_i, sx_i, sy_i, sz_i, egas_i};

// Check the center and all six faces of each leaf, on its own rank.
struct probe {
    double initial_density;
    std::array<double, 4> initial_gravity;
    std::array<std::array<double, 5>, NFACE + 1> final_state;
    std::array<std::array<double, 4>, NFACE + 1> final_gravity;
};
// The mixed mesh consists of the root, eight children and eight grandchildren.
std::array<probe, 1 + 2 * NCHILD> probes;

template<class Function>
void for_each_leaf(Function&& f) {
    for (auto it = node_registry::begin(); it != node_registry::end(); ++it) {
        auto node = it->second.get_ptr().get();
        if (!node->refined()) f(node->get_hydro_grid(), probes.at(node->get_position()));
    }
}

template<class Function>
void for_each_cell(Function&& f) {
    for (int i = 0; i < INX; ++i) {
        for (int j = 0; j < INX; ++j) {
            for (int k = 0; k < INX; ++k) f(i, j, k);
        }
    }
}

void seed_flow(bool direct_halos) {
    opts().optimize_local_communication = direct_halos;
    opts().gravity = opts().hydro = true;
    opts().gravity_backend = gravity_solver::multigrid;
    opts().stop_time = 1.;
    opts().hard_dt = dt;
    opts().hydro_device_kernel_type = OFF;
    opts().hydro_host_kernel_type = LEGACY;
    opts().dual_energy_sw1 = 0.001;
    opts().dual_energy_sw2 = 0.1;
    opts().eos = IDEAL;
    for_each_leaf([](grid& block, probe&) {
        for (int f = 0; f < opts().n_fields; ++f) {
            auto& field = block.get_field(f);
            std::fill(field.begin(), field.end(), 0.);
        }
        const auto& x = block.get_X();
        for (int n = 0; n < H_N3; ++n) {
            const double rho = 1.5 + 0.09*x[0][n] - 0.04*x[1][n] + 0.02*x[2][n];
            const double u = 0.25 + 0.20*x[0][n];
            const double v = -0.18 + 0.13*x[1][n];
            const double w = 0.11 - 0.07*x[2][n];
            block.get_field(rho_i)[n] = block.get_field(spc_i)[n] = rho;
            block.get_field(sx_i)[n] = rho*u;
            block.get_field(sy_i)[n] = rho*v;
            block.get_field(sz_i)[n] = rho*w;
            block.get_field(egas_i)[n] = 1. + 0.5*rho*(u*u + v*v + w*w);
            block.get_field(tau_i)[n] = 1.;
        }
        block.init_z_field();
        for_each_cell([&](int i, int j, int k) {
            // A missing initial solve must affect the first RHS.
            block.set_gravity_cell(i, j, k, 0., {0., 0., 0.});
        });
    });
}

void exchange_halos() {
    std::vector<hpx::future<void>> exchanges;
    for (auto it = node_registry::begin(); it != node_registry::end(); ++it) {
        auto node = it->second.get_ptr().get();
        exchanges.push_back(hpx::async([node]() { node->all_hydro_bounds(); }));
    }
    for (auto& exchange : exchanges) exchange.get();
}

void apply_reference_sources(grid& block) {
    const double inv_2dx = 0.5 / block.get_dx();
    const auto& x = block.get_X();
    for_each_cell([&](int i, int j, int k) {
        const auto cell = block.get_gravity_cell(i, j, k);
        const int n = hindex(i + H_BW, j + H_BW, k + H_BW);
        const double rho = block.get_field(rho_i)[n];
        // The solver stores negative Newtonian Phi. The positive binding potential
        // is -Phi, with g = grad(-Phi). Cross-block gradients were checked separately.
        std::array<double, 3> g = {cell[gx_i], cell[gy_i], cell[gz_i]};
        if (i > 0 && i+1 < INX) g[0] = inv_2dx *
            (block.get_gravity_cell(i-1,j,k)[phi_i] - block.get_gravity_cell(i+1,j,k)[phi_i]);
        if (j > 0 && j+1 < INX) g[1] = inv_2dx *
            (block.get_gravity_cell(i,j-1,k)[phi_i] - block.get_gravity_cell(i,j+1,k)[phi_i]);
        if (k > 0 && k+1 < INX) g[2] = inv_2dx *
            (block.get_gravity_cell(i,j,k-1)[phi_i] - block.get_gravity_cell(i,j,k+1)[phi_i]);

        double work = 0.;
        for (int d = 0; d < NDIM; ++d) work += block.get_field(sx_i + d)[n] * g[d];
        block.get_field(egas_i)[n] += dt * work;
        for (int d = 0; d < NDIM; ++d) {
            const int a = (d + 1) % NDIM, b = (d + 2) % NDIM;
            block.get_field(sx_i + d)[n] += dt * rho * g[d];
            block.get_field(lx_i + d)[n] += dt * rho * (x[a][n]*g[b] - x[b][n]*g[a]);
        }
    });
}

void reference_stage(int rk) {
    // Keep the native hydrodynamic flux and RK operators, substitute the explicit
    // gravitational impulse and work above before next_u applies the RK weight.
    opts().gravity = false;
    for_each_leaf([&](grid& block, probe& p) {
        const double rho = block.get_density(middle, middle, middle);
        const auto gravity = block.get_gravity_cell(middle, middle, middle);
        if (rk == 0) {
            block.store();
            p.initial_density = rho;
            p.initial_gravity = gravity;
        } else {
            double dg = 0.;
            for (int d = 0; d < NDIM; ++d) {
                dg = std::max(dg, std::abs(gravity[gx_i+d] - p.initial_gravity[gx_i+d]));
            }
            if (!(std::abs(rho - p.initial_density) > 1.e-6 && dg > 1.e-6)) {
                throw std::runtime_error("Test flow must change both density and acceleration between RK stages");
            }
        }
        block.compute_fluxes();
        block.compute_sources(0., 0.);
        block.compute_dudt();
        apply_reference_sources(block);
        block.next_u(rk, 0., dt);
        if (rk == NRK - 1) block.dual_energy_update();
    });
    opts().gravity = true;
}

void check_or_record_result(bool record) {
    for_each_leaf([&](grid& block, probe& p) {
        int point = 0;
        auto check = [&](const char* field, int component, double actual, double& expected) {
            if (record) expected = actual;
            else if (!(std::abs(actual - expected) < 2.e-9 * std::max(1., std::abs(expected)))) {
                std::ostringstream message;
                message << std::setprecision(16) << "Coupled " << field << '[' << component
                        << "] in block " << (&p - probes.data()) << " at probe " << point << " is " << actual
                        << ", explicit RK reference is " << expected;
                throw std::runtime_error(message.str());
            }
        };
        for (; point <= NFACE; ++point) {
            std::array<int, NDIM> ijk = {middle, middle, middle};
            if (point < NFACE) ijk[point / 2] = (point % 2 == 0) ? 0 : INX - 1;
            const int n = hindex(ijk[0] + H_BW, ijk[1] + H_BW, ijk[2] + H_BW);
            for (std::size_t f = 0; f < checked_fields.size(); ++f) {
                check("hydro", checked_fields[f], block.get_field(checked_fields[f])[n], p.final_state[point][f]);
            }
            const auto gravity = block.get_gravity_cell(ijk[0], ijk[1], ijk[2]);
            for (int f = 0; f < NGF; ++f) check("gravity", f, gravity[f], p.final_gravity[point][f]);
            const double rho_phi = block.get_field(rho_i)[n] * gravity[phi_i];
            if (!(rho_phi < 0. && std::abs(rho_phi - block.get_field(pot_i)[n]) < 1.e-9)) {
                throw std::runtime_error("Coupled potential-energy field must hold the current rho*Phi");
            }
        }
    });
}

void invalidate_stage() {
    // The first solve sees fresh, finite density. Only next_u applies this floor.
    seed_flow(true);
    opts().rho_floor = std::numeric_limits<double>::infinity();
}

} // namespace

HPX_PLAIN_ACTION(invalidate_stage, invalidate_multigrid_stage_action);
HPX_PLAIN_ACTION(seed_flow, seed_multigrid_flow_action);
HPX_PLAIN_ACTION(exchange_halos, exchange_multigrid_reference_halos_action);
HPX_PLAIN_ACTION(reference_stage, compute_multigrid_reference_stage_action);
HPX_PLAIN_ACTION(check_or_record_result, check_multigrid_coupled_result_action);

template<class Action, class... Args>
void on_all_localities(const std::vector<hpx::id_type>& localities, Args... args) {
    std::vector<hpx::future<void>> tasks;
    for (const auto& loc : localities) tasks.push_back(hpx::async<Action>(loc, args...));
    for (auto& task : tasks) task.get();
}

void check_coupled_step(const node_client& root, const std::vector<hpx::id_type>& localities) {
    on_all_localities<seed_multigrid_flow_action>(localities, false);
    for (int step = 0; step < steps; ++step) {
        for (int rk = 0; rk < NRK; ++rk) {
            if (!root.solve_multigrid_gravity().get().converged) throw std::runtime_error("Reference solve failed");
            on_all_localities<exchange_multigrid_reference_halos_action>(localities);
            on_all_localities<compute_multigrid_reference_stage_action>(localities, rk);
        }
    }
    if (!root.solve_multigrid_gravity().get().converged) throw std::runtime_error("Final reference solve failed");
    on_all_localities<check_multigrid_coupled_result_action>(localities, true);

    on_all_localities<seed_multigrid_flow_action>(localities, true);
    const double actual_dt = root.step(steps).get();
    if (actual_dt != dt) throw std::runtime_error("Unexpected native timestep");
    on_all_localities<check_multigrid_coupled_result_action>(localities, false);
    std::cout << "Two native RK steps match explicit momentum and work at changing stage density\n";

    auto server = root.get_ptr().get();
    server->force_nodes_to_exist({node_location().get_child(0).get_child(0)});
    const auto mesh = server->regrid_gather(false);
    if (mesh.total != 17 || mesh.leaf != 15) throw std::runtime_error("Expected a mixed 15-leaf mesh");
    server->regrid_scatter(0, mesh.total);
    if (!server->form_tree(root.get_unmanaged_gid())) throw std::runtime_error("Expected coarse/fine faces");
    for (bool direct_halos : {false, true}) {
        on_all_localities<seed_multigrid_flow_action>(localities, direct_halos);
        if (root.step(steps).get() != dt) throw std::runtime_error("Unexpected mixed AMR timestep");
        on_all_localities<check_multigrid_coupled_result_action>(localities, !direct_halos);
    }
    std::cout << "Mixed AMR hydro and gravity agree for copied and optimized halos\n";

    on_all_localities<invalidate_multigrid_stage_action>(localities);
    try {
        root.step(steps).get();
    } catch (const std::exception& error) {
        if (std::string(error.what()).find("Invalid multigrid density") == std::string::npos) throw;
        std::cout << "In-step Poisson error returned from the full batch\n";
        return;
    }
    throw std::runtime_error("Expected the first RK density update to fail the Poisson solve");
}

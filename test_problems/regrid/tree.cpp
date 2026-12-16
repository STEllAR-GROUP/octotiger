// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include <hpx/hpx_init.hpp>
#include <hpx/include/components.hpp>
#include <hpx/include/runtime.hpp>

#include "octotiger/node_registry.hpp"
#include "octotiger/problem.hpp"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

void test_prolongation();

static void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

void initialize_regrid_test(bool radiation, bool uniform) {
    auto& o = opts();
    o.n_species = 5;
    o.n_fields = spc_i + o.n_species;
    o.eos = IDEAL;
    o.cfl = 0.4;
    o.radiation = radiation;
    o.gravity = false;
    o.hydro = true;
    o.optimize_local_communication = true;
    o.amr_boundary_kernel_type = AMR_LEGACY;
    o.amrbnd_order = 1;
    o.problem = SOD;
    o.unigrid = uniform;
    o.xscale = 1;
    options::all_localities = hpx::find_all_localities();
    grid::set_scaling_factor(o.xscale);
    grid::set_fgamma(5.0 / 3.0);
    grid::set_min_level(0);
    grid::set_max_level(2);
    grid::static_init();
    // On the mixed mesh, refine just octant 0 after the root splits.
    set_refine_test([](integer level, integer, real x, real y, real z, auto const&, auto const&) {
        return level == 0 || (level == 1 && x < -0.5 && y < -0.5 && z < -0.5);
    });
}
HPX_PLAIN_ACTION(initialize_regrid_test, initialize_regrid_test_action);

static void check_radiation(node_server& node) {
    auto radiation = node.get_hydro_grid().get_rad_grid();
    auto sample = [&] { return radiation->get_field(rad_grid::er_i, RAD_BW, RAD_BW, RAD_BW); };
    require(sample() == 42, "Migration lost the radiation field");
    // The solver writes through the node's radiation pointer. Output uses the grid's pointer.
    node.set_rad_grid(std::vector<real>(NRF * G_N3 / NCHILD, 7.0));
    require(sample() == 7, "Solver and output use different radiation grids");
}

void check_migrated_octant() {
    auto node = node_registry::get(node_location{}.get_child(1)).get_ptr().get();
    require(node->get_position() == 10, "Expected octant 1 to move to position 10");
    check_radiation(*node);
}
HPX_PLAIN_ACTION(check_migrated_octant, check_migrated_octant_action);

static void check_tree(const std::string& test) {
    auto localities = hpx::find_all_localities();
    const bool distributed = test == "migration";
    const bool coarsen = test == "coarsen";
    require(localities.size() == (distributed ? 2 : 1), "Unexpected locality count");
    for (auto const& loc : localities) {
        hpx::async<initialize_regrid_test_action>(loc, coarsen || distributed, coarsen).get();
    }
    // Start at nonzero time to exercise the real parent-to-child transfer.
    auto id = hpx::new_<node_server>(hpx::find_here(), node_location{}, node_client{},
        1.0, 1.0, std::size_t(0), std::size_t(0), std::size_t(0), std::size_t(0)).get();
    auto root = hpx::get_ptr<node_server>(id).get();
    auto& base = root->get_hydro_grid();
    for (int f = 0; f < opts().n_fields; ++f) {
        auto& field = base.get_field(f);
        std::fill(field.begin(), field.end(), f == rho_i || f == spc_i || f == egas_i || f == tau_i ? 1. : 0.);
    }
    // Encode each field and parent index separately to catch wrong pitches,
    // octant offsets and stale hydro halo widths during child creation.
    const auto moment = [](int f, int i, int j, int k) {
        return double((f == rad_grid::er_i ? 16 : f) * (1 + gindex(i, j, k)));
    };
    if (coarsen) {
        auto rad = base.get_rad_grid();
        for (int f = 0; f < NRF; ++f)
            for (int i = 0; i < INX; ++i)
                for (int j = 0; j < INX; ++j)
                    for (int k = 0; k < INX; ++k)
                        rad->set_field(moment(f, i, j, k), f, RAD_BW + i, RAD_BW + j, RAD_BW + k);
    }
    auto regrid = [&] { return root->regrid(id, 0., -1., false, false); };
    require(regrid().leaf == 8, "Expected eight level-1 leaves");
    if (coarsen) {
        for (auto it = node_registry::begin(); it != node_registry::end(); ++it) {
            const auto& loc = it->first;
            if (loc.level() != 1) continue;
            auto rad = it->second.get_ptr().get()->get_hydro_grid().get_rad_grid();
            for (int f = 0; f < NRF; ++f)
                for (int i = 0; i < INX; ++i)
                    for (int j = 0; j < INX; ++j)
                        for (int k = 0; k < INX; ++k)
                            require(rad->get_field(f, RAD_BW + i, RAD_BW + j, RAD_BW + k) ==
                                moment(f, (loc[0] * INX + i) / 2, (loc[1] * INX + j) / 2,
                                    (loc[2] * INX + k) / 2), "Wrong child radiation moment");
        }
    }
    if (distributed) {
        auto node = node_registry::get(node_location{}.get_child(1)).get_ptr().get();
        require(node->get_position() == 2, "Octant 1 must start on locality 0 at position 2");
        node->get_hydro_grid().get_rad_grid()->set_field(42, rad_grid::er_i, RAD_BW, RAD_BW, RAD_BW);
    }
    require(regrid().leaf == (coarsen ? 64 : 15), "Unexpected level-2 leaf count");

    if (coarsen) {
        // Observe child lifetimes without retaining any HPX IDs or node pointers.
        std::vector<std::weak_ptr<rad_grid>> old_leaves;
        for (auto it = node_registry::begin(); it != node_registry::end(); ++it) {
            if (it->first.level() == 2)
                old_leaves.emplace_back(it->second.get_ptr().get()->get_hydro_grid().get_rad_grid());
        }
        auto alive = [](auto const& p) { return !p.expired(); };
        require(old_leaves.size() == 64 && std::all_of(old_leaves.begin(), old_leaves.end(), alive),
            "Missing leaf lifetime probes");
        grid::set_max_level(0);
        require(regrid().total == 1 && node_registry::size() == 1, "Did not collapse to root");
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::any_of(old_leaves.begin(), old_leaves.end(), alive)) {
            require(std::chrono::steady_clock::now() < deadline, "Discarded leaves still own each other");
            hpx::agas::garbage_collect();
            hpx::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    } else if (distributed) {
        hpx::async<check_migrated_octant_action>(localities[1]).get();
    } else {
        // DWD SCF does 11 boundary exchanges per iteration, 10 iterations per regrid.
        // Exercise both sibling and parent readiness, then the next regrid and exchange.
        for (int i = 0; i < 110; ++i) root->enforce_bc();
        require(regrid().leaf == 15, "Repeated exchanges changed refinement");
        root->enforce_bc();
    }
}

int hpx_main(int argc, char** argv) {
    int result = 0;
    try {
        require(argc == 2, "Expected one regridding test name");
        const std::string test(argv[1]);
        if (test == "coarsen" || test == "migration" || test == "exchange") {
            check_tree(test);
        } else {
            initialize_regrid_test(test == "radiation", false);
            if (test == "prolong") {
                test_prolongation();
            } else if (test == "radiation") {
                grid source(1.0 / INX, {-1, -1, -1});
                source.get_rad_grid()->set_field(42, rad_grid::er_i, RAD_BW, RAD_BW, RAD_BW);
                node_server moved(node_location{}.get_child(0), 1, false, 1., 1., {},
                    std::move(source), {}, 0, 0, 0, 1);
                check_radiation(moved);
            } else {
                require(test == "blast", "Unknown regridding test");
                require(!refine_blast(0, 0, 0., 0., 0., {}, {}), "BLAST ignored the refinement cap");
                set_refine_test(refine_blast);
                grid root(2.0 / INX, {-1, -1, -1});
                grid::set_max_level(0);
                require(!root.refine_me(0, -1), "BLAST exceeded level zero");
                grid::set_max_level(1);
                require(root.refine_me(0, -1), "BLAST no longer refines below the limit");
            }
        }
    } catch (std::exception const& e) {
        std::cerr << e.what() << '\n';
        result = 1;
    }
    options::all_localities.clear();
    hpx::finalize();
    return result;
}

int main(int argc, char** argv) {
    return hpx::init(argc, argv);
}

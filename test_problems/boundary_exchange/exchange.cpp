// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include <hpx/hpx_init.hpp>
#include <hpx/include/components.hpp>
#include <hpx/include/runtime.hpp>
#include <hpx/serialization/input_archive.hpp>
#include <hpx/serialization/output_archive.hpp>

#include "octotiger/node_registry.hpp"
#include "octotiger/problem.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static int failures = 0;

static void check(bool ok, const char* message) {
    if (!ok) {
        std::cerr << message << '\n';
        ++failures;
    }
}

static bool near(double a, double b) {
    return std::abs(a - b) < 1.e-12;
}

void configure_boundaries(bool direct, bool legacy) {
    auto& o = opts();
    o.n_species = 5;
    o.n_fields = spc_i + o.n_species;
    o.hydro = o.radiation = true;
    o.gravity = false;
    o.eos = IDEAL;
    o.cfl = 0.4;
    o.clight_retard = 1.;
    o.xscale = 1.;
    o.inflow_bc = true;
    o.optimize_local_communication = direct;
    o.amr_boundary_kernel_type = legacy ? AMR_LEGACY : AMR_OPTIMIZED;
    o.problem = SOD;
    options::all_localities = hpx::find_all_localities();
    grid::set_scaling_factor(o.xscale);
    grid::set_min_level(0);
    grid::set_max_level(2);
    grid::set_fgamma(1.4);
    physics<NDIM>::set_fgamma(1.4);
    physics<NDIM>::set_dual_energy_switches(0.001, 0.1);
    grid::static_init();
    set_refine_test([](integer level, integer, real x, real y, real z, auto const&, auto const&) {
        return level == 0 || (level == 1 && x < -0.5 && y < -0.5 && z < -0.5);
    });
}
HPX_PLAIN_ACTION(configure_boundaries, configure_boundaries_action);

static void check_reconstruction(rad_grid& rad) {
    // All three cells satisfy |F| < cE, but separately reconstructed
    // components at the middle cell's +x face can violate that bound.
    const int mid = RAD_BW + INX / 2;
    for (int i = 0; i < RAD_NX; ++i)
        for (int j = 0; j < RAD_NX; ++j)
            for (int k = 0; k < RAD_NX; ++k) {
                rad.set_field(1., rad_grid::er_i, i, j, k);
                rad.set_field(i < mid ? -.79 : (i == mid ? .1 : .99), rad_grid::fx_i, i, j, k);
                rad.set_field(i < mid ? .60 : (i == mid ? .99 : .1), rad_grid::fy_i, i, j, k);
                for (int f = rad_grid::fz_i; f < NRF; ++f) rad.set_field(0., f, i, j, k);
            }
    rad.store();
    rad.compute_flux(0.);
    rad.advance(1.e-6, 1.);
    check(std::isfinite(rad.get_field(rad_grid::fx_i, mid, mid, mid)),
        "Oblique radiation reconstruction invalidated the M1 flux");
}

static void check_local() {
    // Force serialization even when HPX can deliver local actions directly.
    std::vector<char> buffer;
    {
        hpx::serialization::output_archive out(buffer);
        out << opts();
    }
    options received{};
    received.amr_boundary_kernel_type = AMR_LEGACY;
    hpx::serialization::input_archive in(buffer);
    in >> received;
    check(received.amr_boundary_kernel_type == AMR_OPTIMIZED, "HPX lost the AMR kernel selection");

    grid source(1. / INX, {-1., -1., -1.});
    source.get_rad_grid()->set_field(42., rad_grid::er_i, RAD_BW, RAD_BW, RAD_BW);
    node_server moved(node_location{}.get_child(0), 1, false, 1., 1., {},
        std::move(source), {}, 0, 0, 0, 1);
    auto& g = moved.get_hydro_grid();
    auto rad = g.get_rad_grid();
    auto sample = [&] { return rad->get_field(rad_grid::er_i, RAD_BW, RAD_BW, RAD_BW); };
    check(sample() == 42., "Migration lost the radiation data");
    moved.set_rad_grid(std::vector<real>(NRF * G_N3 / NCHILD, 7.));
    check(sample() == 7., "The migrated solver writes to a different radiation grid");

    rad->set_X(g.get_X());
    check_reconstruction(*rad);

    opts().problem = AMR_TEST;
    auto& rho = g.get_field(rho_i);
    for (auto face : geo::face::full_set()) {
        std::fill(rho.begin(), rho.end(), 42.);
        g.set_physical_boundaries(face, 0.);
        bool correct = true;
        for (int i = 0; i < H_NX; ++i)
            for (int j = 0; j < H_NX; ++j)
                for (int k = 0; k < H_NX; ++k) {
                    const int index[] = {i, j, k};
                    const int x = index[face.get_dimension()];
                    const bool ghost = face.get_side() == geo::MINUS ? x < H_BW : x >= H_BW + INX;
                    const int n = hindex(i, j, k);
                    correct &= rho[n] == (ghost ? g.get_X()[YDIM][n] : 42.);
                }
        check(correct, "AMR_TEST changed the wrong physical boundary slab");
    }
}

enum class profile { flat, ramp, cold, smooth, streaming };

void fill_leaves(profile state) {
    for (auto it = node_registry::begin(); it != node_registry::end(); ++it) {
        auto p = it->second.get_ptr().get();
        if (p->refined()) continue;
        auto const& loc = it->first;
        auto& g = p->get_hydro_grid();
        auto rad = g.get_rad_grid();
        for (int i = 0; i < INX; ++i)
            for (int j = 0; j < INX; ++j)
                for (int k = 0; k < INX; ++k) {
                    const int n = hindex(i + H_BW, j + H_BW, k + H_BW);
                    const bool right = loc.level() == 1 && loc[0] == 1;
                    if (state == profile::flat) {
                        g.get_field(egas_i)[n] = 8.;
                    } else if (state == profile::ramp) {
                        const int d = loc.level() == 1 ? std::max({loc[0] ? i + 1 : 0,
                            loc[1] ? j + 1 : 0, loc[2] ? k + 1 : 0}) : 0;
                        g.get_field(egas_i)[n] = 8. + 2. * d;
                    } else if (state == profile::cold) {
                        const double m = !right ? 2. : (i == 0 ? 1. : 0.);
                        g.get_field(sx_i)[n] = m;
                        g.get_field(egas_i)[n] = .01 + .5 * m * m;
                        g.get_field(tau_i)[n] = std::pow(.01, 1. / 1.4);
                    } else if (state == profile::smooth) {
                        const double e = right ? 2. + i : 1.;
                        rad->set_field(e, rad_grid::er_i, i + RAD_BW, j + RAD_BW, k + RAD_BW);
                        rad->set_field(.5 * e, rad_grid::fx_i, i + RAD_BW, j + RAD_BW, k + RAD_BW);
                    } else {
                        rad->set_field(right ? 1. : 2., rad_grid::er_i, i + RAD_BW, j + RAD_BW, k + RAD_BW);
                        rad->set_field(!right ? -1.99 : (i == 0 ? -.99 : -.01),
                            rad_grid::fx_i, i + RAD_BW, j + RAD_BW, k + RAD_BW);
                    }
                }
    }
}
HPX_PLAIN_ACTION(fill_leaves, fill_leaves_action);

// Octant zero is refined, so the level-two leaves abut coarse leaves
// on the three upper faces. Encode global cell indices to detect quadrant
// swaps, reversed faces and incorrect conversion of chi*dx at refinement.
static void check_optical_depth(node_server& node, const node_location& loc) {
    auto rad = node.get_hydro_grid().get_rad_grid();
    auto* depth = rad->begin_tau_exchange(node.refined());
    const auto value = [&](int i, int j, int k, int ratio) {
        const auto x = (INX * loc[0] + i - RAD_BW) / ratio;
        const auto y = (INX * loc[1] + j - RAD_BW) / ratio;
        const auto z = (INX * loc[2] + k - RAD_BW) / ratio;
        return (1. + z + 2 * INX * (y + 2 * INX * x)) / ratio;
    };
    if (!node.refined()) {
        for (int i = RAD_BW; i < RAD_BW + INX; ++i)
            for (int j = RAD_BW; j < RAD_BW + INX; ++j)
                for (int k = RAD_BW; k < RAD_BW + INX; ++k)
                    depth[rindex(i, j, k)] = value(i, j, k, 1);
    }
    node.all_rad_bounds(0.);
    rad->end_tau_exchange();
    if (loc.level() != 2) return;
    for (const auto face : geo::face::full_set()) {
        if (loc.is_physical_boundary(face)) continue;
        const bool coarse = face.get_side() == geo::PLUS && loc[face.get_dimension()] == 1;
        std::array<integer, NDIM> lb, ub;
        get_boundary_size(lb, ub, face.to_direction(), OUTER, INX, RAD_BW, 1);
        for (int i = lb[0]; i < ub[0]; ++i)
            for (int j = lb[1]; j < ub[1]; ++j)
                for (int k = lb[2]; k < ub[2]; ++k)
                    if (depth[rindex(i, j, k)] != value(i, j, k, coarse ? 2 : 1))
                        throw std::runtime_error(coarse ? "Wrong coarse-fine optical depth" :
                            "Wrong same-level optical depth");
    }
}

enum class boundary_mode { energy, moments, optical_depth };

void exchange_boundaries(boundary_mode mode) {
    std::vector<hpx::future<void>> pending;
    for (auto it = node_registry::begin(); it != node_registry::end(); ++it) {
        auto p = it->second.get_ptr().get();
        pending.push_back(hpx::async([p, mode, loc = it->first] {
            if (mode == boundary_mode::optical_depth) {
                check_optical_depth(*p, loc);
            } else if (mode == boundary_mode::moments) {
                auto& g = p->get_hydro_grid();
                g.get_rad_grid()->set_X(g.get_X());
                p->all_rad_bounds(0.0);
            } else {
                p->energy_hydro_bounds();
            }
        }));
    }
    for (auto& f : pending) f.get();
}
HPX_PLAIN_ACTION(exchange_boundaries, exchange_boundaries_action);

template<class Action, class Arg>
static void on_all(Arg arg) {
    std::vector<hpx::future<void>> pending;
    for (auto const& loc : options::all_localities)
        pending.push_back(hpx::async<Action>(loc, arg));
    for (auto& f : pending) f.get();
}

static constexpr int hi = H_BW + INX, mid = H_BW + 2;

bool check_diagonals() {
    auto p = node_registry::get(node_location{}.get_child(0).get_child(7)).get_ptr().get();
    auto const& e = p->get_hydro_grid().get_field(egas_i);
    // Only the xy and xyz slopes contribute at the edge, only xyz at the corner.
    return near(e[hindex(hi, hi, mid)], 9.875) && near(e[hindex(hi, hi, hi)], 9.96875);
}
HPX_PLAIN_ACTION(check_diagonals, check_diagonals_action);

static void check_hydro(node_server& root, grid& g) {
    on_all<fill_leaves_action>(profile::flat);
    root.enforce_bc();
    on_all<fill_leaves_action>(profile::ramp);
    // The -x neighbor is a leaf. Only its first layer is needed.
    const int first = hindex(H_BW - 1, mid, mid);
    const int second = hindex(H_BW - 2, mid, mid);
    g.get_field(egas_i)[first] = g.get_field(egas_i)[second] = 42.;
    on_all<exchange_boundaries_action>(boundary_mode::energy);
    check(g.get_field(egas_i)[first] == 8. && g.get_field(egas_i)[second] == 42.,
        "Leaf-to-leaf exchange must use exactly one energy layer");
    const int ghost = hindex(hi, mid, mid);
    const int cell = hindex(hi - 1, mid, mid);
    check(near(g.get_field(egas_i)[ghost], 9.5), "Energy-only exchange used stale coarse data");
    check(hpx::async<check_diagonals_action>(options::all_localities.back()).get(),
        "Energy-only interpolation missed an edge or corner");
    // Internal energy 0.975 lies between 10% of the correct and stale maxima.
    g.get_field(sx_i)[cell] = std::sqrt(2. * (8. - .975));
    g.get_field(tau_i)[cell] = .25;
    g.dual_energy_update();
    check(near(g.get_field(tau_i)[cell], std::pow(.975, 1. / 1.4)), "Wrong dual-energy decision");
    g.get_field(sx_i)[cell] = 0.;
    root.enforce_bc();
    check(near(g.get_field(egas_i)[ghost], 9.5), "Full exchange flattened a linear energy profile");

    on_all<fill_leaves_action>(profile::cold);
    root.enforce_bc();
    double mass = 0., momentum = 0., energy = 0.;
    for (int i = hi; i < hi + 2; ++i)
        for (int j = mid; j < mid + 2; ++j)
            for (int k = mid; k < mid + 2; ++k) {
                const auto n = hindex(i, j, k);
                const auto r = g.get_field(rho_i)[n];
                const auto m = g.get_field(sx_i)[n];
                const auto e = g.get_field(egas_i)[n];
                check(r > 0. && e > .5 * m * m / r, "Nonpositive internal energy in a hydro ghost");
                mass += r;
                momentum += m;
                energy += e;
            }
    check(near(mass, 8.) && near(momentum, 8.) && near(energy, 8. * .51),
        "Hydro ghost interpolation changed the parent mean");
}

static void check_radiation(rad_grid& rad) {
    const int i = RAD_BW + INX, j = RAD_BW + 2;
    on_all<fill_leaves_action>(profile::smooth);
    on_all<exchange_boundaries_action>(boundary_mode::moments);
    for (int layer = 0; layer < RAD_BW; ++layer) {
        const double e = 1.75 + .5 * layer;
        check(near(rad.get_field(rad_grid::er_i, i + layer, j, j), e) &&
            near(rad.get_field(rad_grid::fx_i, i + layer, j, j), .5 * e),
            "Radiation interpolation flattened an admissible slope");
    }

    on_all<fill_leaves_action>(profile::streaming);
    on_all<exchange_boundaries_action>(boundary_mode::moments);
    double energy = 0., flux = 0.;
    for (int x = i; x < i + 2; ++x) {
        const double e = rad.get_field(rad_grid::er_i, x, j, j);
        const double f = rad.get_field(rad_grid::fx_i, x, j, j);
        check(e > 0. && std::abs(f) <= e, "Radiation ghost exceeds the light speed bound");
        energy += e;
        flux += f;
    }
    check(near(energy, 2.) && near(flux, -1.98), "Radiation interpolation changed the parent mean");
    rad.store();
    rad.compute_flux(0.);
    rad.advance(1.e-6, 1.);
    for (int f = rad_grid::er_i; f <= rad_grid::fz_i; ++f)
        check(std::isfinite(rad.get_field(f, i - 1, j, j)), "Nonfinite radiation update at AMR face");
}

static void check_tree(bool direct, bool legacy, bool distributed) {
    const auto locs = hpx::find_all_localities();
    if (locs.size() != (distributed ? 2 : 1)) throw std::runtime_error("Unexpected HPX locality count");
    for (auto const& loc : locs)
        hpx::async<configure_boundaries_action>(loc, direct, legacy).get();
    auto id = hpx::new_<node_server>(hpx::find_here(), node_location{}, node_client{},
        1., 1., std::size_t(0), std::size_t(0), std::size_t(0), std::size_t(0)).get();
    auto root = hpx::get_ptr<node_server>(id).get();
    auto& base = root->get_hydro_grid();
    for (int f : {rho_i, spc_i, tau_i, egas_i}) {
        auto& field = base.get_field(f);
        std::fill(field.begin(), field.end(), 1.);
    }
    auto regrid = [&] { return root->regrid(id, 0., -1., false, false); };
    const auto uniform = regrid();
    if (uniform.leaf != 8) throw std::runtime_error("Expected eight level-one leaves");
    check(uniform.amr_bnd == 0, "Physical boundaries counted as AMR interfaces");
    // Octant 1 moves from position 2 to 10, crossing localities in the TCP test.
    {
        auto p = node_registry::get(node_location{}.get_child(1)).get_ptr().get();
        p->get_hydro_grid().get_rad_grid()->set_field(42., rad_grid::er_i, RAD_BW, RAD_BW, RAD_BW);
    }
    const auto mixed = regrid();
    if (mixed.leaf != 15) throw std::runtime_error("Expected only octant zero to split");
    // Each of the three internal faces of the split octant has four fine neighbors.
    check(mixed.amr_bnd == 12, "Wrong number of coarse-fine interfaces");
    on_all<exchange_boundaries_action>(boundary_mode::moments);
    auto parent = node_registry::get(node_location{}.get_child(0)).get_ptr().get();
    auto rad = parent->get_hydro_grid().get_rad_grid();
    check(rad->get_field(rad_grid::er_i, RAD_BW + INX, RAD_BW, RAD_BW) == 42.,
        "Neighbor did not receive the migrated radiation data");
    auto fine = node_registry::get(node_location{}.get_child(0).get_child(1)).get_ptr().get();
    check_hydro(*root, fine->get_hydro_grid());
    check_radiation(*fine->get_hydro_grid().get_rad_grid());
    on_all<exchange_boundaries_action>(boundary_mode::optical_depth);
}

int hpx_main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "local") {
            configure_boundaries(true, false);
            check_local();
        } else if (argc == 3 || argc == 4) {
            check_tree(std::string(argv[1]) == "direct", std::string(argv[2]) == "legacy", argc == 4);
        } else {
            throw std::runtime_error("Expected local or an exchange mode and AMR kernel");
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        ++failures;
    }
    options::all_localities.clear();
    hpx::finalize();
    return failures != 0;
}

int main(int argc, char** argv) {
    return hpx::init(argc, argv);
}

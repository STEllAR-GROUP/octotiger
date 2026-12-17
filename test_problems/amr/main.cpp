//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <hpx/hpx_init.hpp>
#include <hpx/modules/serialization.hpp>

#include "octotiger/node_server.hpp"
#include "octotiger/unitiger/physics_impl.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

void test_amr_geometry(bool energy);
void test_radiation_amr();
void test_hydro_synchronization();

namespace {
void test_options() {
	options src{}, dst{};
	src.amr_boundary_kernel_type = AMR_CUDA;
	dst.amr_boundary_kernel_type = AMR_LEGACY;
	std::vector<char> bytes;
	{
		hpx::serialization::output_archive out(bytes);
		out << src;
	}
	hpx::serialization::input_archive in(bytes);
	in >> dst;
	if (dst.amr_boundary_kernel_type != src.amr_boundary_kernel_type) {
		throw std::runtime_error("HPX dropped the AMR kernel selection");
	}
}

void test_migration() {
	opts().radiation = true;
	const auto loc = node_location{}.get_child(0).get_child(7);
	grid source(.5 / INX, {-.5, -.5, -.5});
	source.get_rad_grid()->set_field(123., rad_grid::er_i, RAD_BW, RAD_BW, RAD_BW);
	auto node = std::make_unique<node_server>(loc, 1, false, 1., 1., std::array<integer, NCHILD>{},
		std::move(source), std::vector<hpx::id_type>{}, 0, 0, 0, 0);
	auto restored = node->get_hydro_grid().get_rad_grid();
	if (restored->get_field(rad_grid::er_i, RAD_BW, RAD_BW, RAD_BW) != 123.) {
		throw std::runtime_error("Migrated radiation data was lost");
	}

	// Feed all directions through the receive channels of an interior block.
	// Adjacent stencils overlap. A linear profile checks every fine ghost
	// against the same parent irrespective of packet arrival order.
	rad_grid parent(1. / INX);
	for (int i = 0; i < RAD_NX; ++i) {
		for (int j = 0; j < RAD_NX; ++j) {
			for (int k = 0; k < RAD_NX; ++k) {
				parent.set_field(10. + i + j + k, rad_grid::er_i, i, j, k);
				for (int f = rad_grid::fx_i; f <= rad_grid::fz_i; ++f) {
					parent.set_field(0., f, i, j, k);
				}
			}
		}
	}
	std::vector<hpx::future<void>> arrivals;
	for (auto dir : geo::direction::full_set()) {
		std::array<integer, NDIM> lo, hi;
		get_boundary_size(lo, hi, dir, OUTER, INX / 2, H_BW);
		for (int d = 0; d < NDIM; ++d) {
			lo[d] = std::max(lo[d] - 1, integer(0)) + INX / 2;
			hi[d] = std::min(hi[d] + 1, integer(HS_NX)) + INX / 2;
		}
		arrivals.push_back(hpx::async([&node, dir, packet = parent.get_subset(lo, hi)]() mutable {
			node->recv_rad_amr_boundary(std::move(packet), dir, 0);
		}));
	}
	node->collect_radiation_bounds(node->get_time());
	for (auto &arrival : arrivals) {
		arrival.get();
	}
	const auto outside = [](int i) { return i < RAD_BW || i >= RAD_BW + INX; };
	for (int i = 0; i < RAD_NX; ++i) {
		for (int j = 0; j < RAD_NX; ++j) {
			for (int k = 0; k < RAD_NX; ++k) {
				if (outside(i) || outside(j) || outside(k)) {
					const auto expected = 10. + .5 * (i + j + k) + 3 * (.5 * (INX + RAD_BW) - .25);
					if (restored->get_field(rad_grid::er_i, i, j, k) != expected) {
						throw std::runtime_error("Radiation halo on the migrated grid disagrees with its parent");
					}
				}
			}
		}
	}
	if (restored->get_field(rad_grid::er_i, RAD_BW, RAD_BW, RAD_BW) != 123.) {
		throw std::runtime_error("Radiation halo modified a migrated interior cell");
	}
}
}

int hpx_main(int argc, char **argv) {
	physics<NDIM>::set_n_species(1);
	physics<NDIM>::update_n_field();
	physics<NDIM>::set_fgamma(5. / 3.);
	physics<NDIM>::set_dual_energy_switches(.001, .1);
	opts().n_fields = physics<NDIM>::field_count();
	opts().n_species = 1;
	opts().cfl = .4;
	opts().xscale = 1.;
	opts().problem = SOD;
	opts().gravity = opts().radiation = false;
	opts().optimize_local_communication = true;
	opts().amr_boundary_kernel_type = AMR_OPTIMIZED;
	opts().clight_retard = 1.;
	physcon().c = 1.;
	grid::set_scaling_factor(1.);
	grid::static_init();

	const std::string test = argc == 2 ? argv[1] : "";
	try {
		if (test == "geometry" || test == "energy_local" || test == "energy_packed") {
			opts().optimize_local_communication = test != "energy_packed";
			test_amr_geometry(test != "geometry");
		} else if (test == "radiation") {
			test_radiation_amr();
		} else if (test == "migration") {
			test_migration();
		} else if (test == "synchronization") {
			test_hydro_synchronization();
		} else if (test == "options") {
			test_options();
		} else {
			throw std::runtime_error("Unknown AMR test case");
		}
	} catch (const std::exception &error) {
		std::cerr << test << " failed. " << error.what() << '\n';
		hpx::finalize();
		return 1;
	}
	return hpx::finalize();
}

int main(int argc, char **argv) {
	return hpx::init(argc, argv);
}

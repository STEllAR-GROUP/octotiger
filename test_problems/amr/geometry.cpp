//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "octotiger/grid.hpp"
#include "octotiger/node_registry.hpp"
#include "octotiger/options.hpp"
#include "octotiger/problem.hpp"
#include "octotiger/test_problems/amr/amr.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
void check_physical_faces() {
	grid g(0.5, {0., 0., 0.});
	auto &rho = g.get_field(rho_i);
	const auto &x = g.get_X();
	constexpr real untouched = -111.;
	for (const auto face : geo::face::full_set()) {
		std::fill(rho.begin(), rho.end(), untouched);
		g.set_physical_boundaries(face, 0.);
		for (int i = 0; i != H_NX; ++i) {
			for (int j = 0; j != H_NX; ++j) {
				for (int k = 0; k != H_NX; ++k) {
					const int pos[] = {i, j, k};
					const int n = pos[face.get_dimension()];
					const bool in_face = face.get_side() == geo::MINUS ? n < H_BW : n >= H_BW + INX;
					const auto q = hindex(i, j, k);
					const real expected = in_face ? amr_test_analytic(x[XDIM][q], x[YDIM][q], x[ZDIM][q]) : untouched;
					if (rho[q] != expected) {
						throw std::runtime_error("Incorrect AMR_TEST ghost fill on face " + std::to_string(integer(face)));
					}
				}
			}
		}
	}
}

void check_energy(node_server &root) {
	const auto parent = node_location{}.get_child(7);
	auto fine_node = node_registry::get(parent.get_child(0)).get_ptr().get();
	auto &fine = fine_node->get_hydro_grid();
	for (auto dir : geo::direction::full_set()) {
		for (bool leaf : {true, false}) {
			std::array<integer, NDIM> lo, hi;
			const auto expected = get_boundary_size(lo, hi, dir, INNER, INX, H_BW, leaf ? 1 : 2);
			if (fine.get_hydro_boundary(dir, true, leaf).size() != expected) {
				throw std::runtime_error("Wrong energy packet size");
			}
		}
	}
	for (auto kernel : {AMR_LEGACY, AMR_OPTIMIZED}) {
		opts().amr_boundary_kernel_type = kernel;
		for (auto it = node_registry::begin(); it != node_registry::end(); ++it) {
			auto block = it->second.get_ptr().get();
			auto &g = block->get_hydro_grid();
			for (int i = 0; i < H_N3; ++i) {
				g.get_field(egas_i)[i] = g.get_X()[XDIM][i] < 0. ? 10. : 8.;
				g.get_field(rho_i)[i] = g.get_field(spc_i)[i] = 1.;
				g.get_field(sx_i)[i] = std::sqrt(2. * (8. - .975));
			}
		}
		root.enforce_bc();

		// Only the second coarse cell changes. Its old value flattens the
		// slope, giving a ghost of 10 instead of 9.5 and suppressing tau.
		for (int ci : {0, 2, 4, 6}) {
			auto neighbor = node_registry::get(node_location{}.get_child(ci)).get_ptr().get();
			auto &energy = neighbor->get_hydro_grid().get_field(egas_i);
			for (int j = H_BW; j < H_BW + INX; ++j) {
				for (int k = H_BW; k < H_BW + INX; ++k) {
					energy[hindex(H_BW + INX - 2, j, k)] = 12.;
				}
			}
		}
		std::vector<hpx::future<void>> exchanges;
		for (auto it = node_registry::begin(); it != node_registry::end(); ++it) {
			exchanges.push_back(hpx::async([node = it->second.get_ptr().get()] { node->energy_hydro_bounds(); }));
		}
		for (auto &exchange : exchanges) {
			exchange.get();
		}
		// Include the edges and corners where the slope depends on
		// diagonal neighbors of the parent.
		for (int j = H_BW - 1; j <= H_BW + INX; ++j) {
			for (int k = H_BW - 1; k <= H_BW + INX; ++k) {
				const auto ghost = fine.get_field(egas_i)[hindex(H_BW - 1, j, k)];
				if (ghost != 9.5) {
					throw std::runtime_error("Expected ghost energy 9.5, got " + std::to_string(ghost)
						+ " at j=" + std::to_string(j) + ", k=" + std::to_string(k));
				}
			}
		}
		const auto mid = H_BW + INX / 2;
		const auto cell = hindex(H_BW, mid, mid);
		fine.get_field(tau_i)[cell] = .42;
		fine.dual_energy_update();
		const auto tau = fine.get_field(tau_i)[cell];
		if (!(std::abs(tau - std::pow(.975, .6)) < 1.e-12)) {
			throw std::runtime_error("Wrong dual energy at the AMR interface, tau = " + std::to_string(tau));
		}
	}
}

void check_tree(bool energy) {
	// Refine the root and then one of its children.
	grid::set_max_level(2);
	set_refine_test([](integer level, integer, real x, real y, real z, const auto &, const auto &) {
		return level == 0 || (level == 1 && x > 0.5 && y > 0.5 && z > 0.5);
	});
	node_client client(hpx::new_<node_server>(hpx::find_here()));
	auto root = client.get_ptr().get();
	const auto check = [&](std::uint64_t leaves, std::uint64_t faces) {
		const auto count = root->regrid(client.get_gid(), grid::get_omega(), -1., false, false);
		if (count.leaf != leaves || count.amr_bnd != faces) {
			throw std::runtime_error("Expected " + std::to_string(leaves) + " leaves and " + std::to_string(faces)
				+ " AMR faces, got " + std::to_string(count.leaf) + " and " + std::to_string(count.amr_bnd));
		}
	};
	check(8, 0);
	// Refining one corner puts four fine faces on each of its three interior sides.
	check(15, 12);
	if (energy) {
		check_energy(*root);
	}
	set_refine_test([](integer level, const auto &...) { return level == 0; });
	check(8, 0);
}
}

void test_amr_geometry(bool energy) {
	struct restore_settings {
		problem_type problem = opts().problem;
		init_func_type init = get_problem();
		refine_test_type refine = get_refine_test();
		std::vector<hpx::id_type> localities = std::move(options::all_localities);

		~restore_settings() {
			node_registry::clear();
			options::all_localities.swap(localities);
			opts().problem = problem;
			set_problem(init);
			set_refine_test(refine);
		}
	} restore;

	opts().problem = AMR_TEST;
	options::all_localities = {hpx::find_here()};
	set_problem(amr_test);
	if (!energy) {
		check_physical_faces();
	}
	check_tree(energy);
}

//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "octotiger/node_server.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>

struct hydro_sync_test {
	// A new or migrated node can start at a nonzero hydro cycle.
	static constexpr std::size_t cycle = 37;

	static node_client make_node(const node_location &loc) {
		return node_client(hpx::new_<node_server>(hpx::find_here(), loc, node_client{}, 1., 1.,
			std::size_t(0), cycle, std::size_t(0), std::size_t(0)));
	}

	static void delayed_reader() {
		// Two adjacent level-two blocks use separate coarse stencils. Delay
		// the leaf's stencil so its read of the refined block happens last.
		const node_location root;
		auto slow = make_node(root.get_child(0));
		auto ready = make_node(root.get_child(1));
		auto leaf = make_node(root.get_child(0).get_child(7));
		auto refined = make_node(root.get_child(1).get_child(6));
		auto fine = make_node(root.get_child(1).get_child(6).get_child(0));
		auto l = leaf.get_ptr().get();
		auto p = refined.get_ptr().get();
		auto child = fine.get_ptr().get();
		auto slow_parent = slow.get_ptr().get();
		auto ready_parent = ready.get_ptr().get();
		geo::direction right;
		right.set(1, 0, 0);
		l->neighbors[right] = refined;
		p->neighbors[right.flip()] = leaf;
		l->parent = slow;
		p->parent = ready;
		p->is_refined = true;
		p->children[0] = fine;
		p->amr_flags.resize(NCHILD);
		p->amr_flags[0].fill(true);
		child->parent = refined;
		ready_parent->hydro_ready.signal(ready_parent->hydro_amr_phase());
		slow_parent->hydro_ready.signal(slow_parent->hydro_interior_phase());

		// One child actually reads the parent. Supply the other restrictions
		// directly, including the next cycle's data, to force the race.
		auto &current = child->grid_ptr->get_field(egas_i);
		auto &next = p->grid_ptr->get_field(egas_i);
		std::fill(current.begin(), current.end(), 10.);
		std::fill(next.begin(), next.end(), 20.);
		for (auto ci : geo::octant::full_set()) {
			if (ci != 0) {
				p->recv_hydro_children(child->grid_ptr->get_restrict(), ci, cycle);
			}
			p->recv_hydro_children(p->grid_ptr->get_restrict(), ci, cycle + 1);
		}

		auto fine_read = hpx::async([child] { child->all_hydro_bounds(); });
		auto read = hpx::async([l] { l->all_hydro_bounds(); });
		auto write = hpx::async([p] {
			p->all_hydro_bounds();
			p->exchange_interlevel_hydro_data();
		});
		fine_read.get(); // The parent must publish its stencil before waiting.
		const bool early = write.wait_for(std::chrono::milliseconds(20)) == hpx::future_status::ready;
		slow_parent->hydro_ready.signal(slow_parent->hydro_amr_phase());
		read.get();
		write.get();

		// Drain the upward sends before releasing their destination components.
		slow_parent->child_hydro_channels[7].get_future(cycle).get();
		ready_parent->child_hydro_channels[6].get_future(cycle).get();
		ready_parent->child_hydro_channels[6].get_future(cycle + 1).get();
		l->clear_family();
		p->clear_family();
		child->clear_family();

		const auto mid = H_BW + INX / 2;
		const auto ghost = l->grid_ptr->get_field(egas_i)[hindex(H_BW + INX, mid, mid)];
		if (early || ghost != 10. || next[hindex(H_BW, mid, mid)] != 20.) {
			throw std::runtime_error("Restriction overwrote a local neighbor's hydro boundary before its read");
		}
	}
};

void test_hydro_synchronization() {
	hydro_sync_test::delayed_reader();

	// Diagnostics and SCF perform many exchanges without a regrid.
	auto root = hydro_sync_test::make_node(node_location{});
	auto block = root.get_ptr().get();
	for (int i = 0; i != 64; ++i) {
		block->all_hydro_bounds();
	}
}

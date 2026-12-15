//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <array>
#include <fstream>
#include <iostream>
#include <streambuf>

#include <hpx/async_combinators/when_all.hpp>
#include <hpx/include/performance_counters.hpp>
#include <hpx/include/lcos.hpp>
#include <hpx/include/util.hpp>
#include <hpx/modules/threading_base.hpp>
#include <sys/stat.h>
#if !defined(_MSC_VER)
#include <unistd.h>
#endif
#ifdef HPX_HAVE_APEX
#include <apex_api.hpp>
#endif

#include "octotiger/defs.hpp"
#include "octotiger/future.hpp"
#include "octotiger/node_registry.hpp"
#include "octotiger/node_server.hpp"
#include "octotiger/options.hpp"
#include "octotiger/problem.hpp"
#include "octotiger/taylor.hpp"
#include "octotiger/util.hpp"
#include "octotiger/interaction_types.hpp"
#include "octotiger/monopole_interactions/monopole_kernel_interface.hpp"
#include "octotiger/multipole_interactions/multipole_kernel_interface.hpp"
#include "octotiger/unitiger/hydro_impl/hydro_boundary_exchange.hpp"

HPX_REGISTER_COMPONENT(hpx::components::managed_component<node_server>, node_server);

hpx::mutex node_server::node_count_mtx;
node_count_type node_server::cumulative_node_count;
bool node_server::static_initialized(false);
std::atomic<integer> node_server::static_initializing(0);

std::uint64_t node_server::cumulative_nodes_count(bool reset) {
	std::lock_guard<hpx::mutex> lock(node_count_mtx);
	if (reset) {
		cumulative_node_count.total = 0;
	}
	return cumulative_node_count.total;
}

std::uint64_t node_server::cumulative_leafs_count(bool reset) {
	std::lock_guard<hpx::mutex> lock(node_count_mtx);
	if (reset) {
		cumulative_node_count.leaf = 0;
	}
	return cumulative_node_count.leaf;
}

std::uint64_t node_server::cumulative_amrs_count(bool reset) {
	std::lock_guard<hpx::mutex> lock(node_count_mtx);
	if (reset) {
		cumulative_node_count.amr_bnd = 0;
	}
	return cumulative_node_count.amr_bnd;
}

void node_server::register_counters() {
	hpx::performance_counters::install_counter_type("/octotiger/subgrids", &cumulative_nodes_count, "total number of subgrids processed");
	hpx::performance_counters::install_counter_type("/octotiger/subgrid_leaves", &cumulative_leafs_count, "total number of subgrid leaves processed");
	hpx::performance_counters::install_counter_type("/octotiger/amr_bounds", &cumulative_amrs_count, "total number of amr bounds processed");
}

real node_server::get_rotation_count() const {
	if (opts().problem == DWD) {
		return rotational_time / (2.0 * M_PI);
	}
	return current_time;
}

future<void> node_server::exchange_flux_corrections() {
	const geo::octant ci = my_location.get_child_index();
	constexpr auto full_set = geo::face::full_set();
	for (auto &f : full_set) {
		const auto face_dim = f.get_dimension();
		auto const &this_aunt = aunts[f];
		if (!this_aunt.empty()) {
			std::array<integer, NDIM> lb, ub;
			lb[XDIM] = lb[YDIM] = lb[ZDIM] = 0;
			ub[XDIM] = ub[YDIM] = ub[ZDIM] = INX;
			if (f.get_side() == geo::MINUS) {
				lb[face_dim] = 0;
			} else {
				lb[face_dim] = INX;
			}
			ub[face_dim] = lb[face_dim] + 1;
			auto data = grid_ptr->get_flux_restrict(lb, ub, face_dim);
			this_aunt.send_hydro_flux_correct(std::move(data), f.flip(), ci);
		}
	}

	return hpx::annotated_function([this]() -> future<void> {
	constexpr integer size = geo::face::count() * geo::quadrant::count();
	std::array<future<void>, size> futs;
	for (auto &f : futs) {
		f = hpx::make_ready_future();
	}
	integer index = 0;
	for (auto const &f : geo::face::full_set()) {
		if (this->nieces[f] == +1) {
			for (auto const &quadrant : geo::quadrant::full_set()) {
				futs[index++] = niece_hydro_channels[f][quadrant].get_future().then(
				hpx::annotated_function([this, f, quadrant](future<std::vector<real> > &&fdata) -> void {
					const auto face_dim = f.get_dimension();
					std::array<integer, NDIM> lb, ub;
					switch (face_dim) {
						case XDIM:
						lb[XDIM] = f.get_side() == geo::MINUS ? 0 : INX;
						lb[YDIM] = quadrant.get_side(0) * (INX / 2);
						lb[ZDIM] = quadrant.get_side(1) * (INX / 2);
						ub[XDIM] = lb[XDIM] + 1;
						ub[YDIM] = lb[YDIM] + (INX / 2);
						ub[ZDIM] = lb[ZDIM] + (INX / 2);
						break;
						case YDIM:
						lb[XDIM] = quadrant.get_side(0) * (INX / 2);
						lb[YDIM] = f.get_side() == geo::MINUS ? 0 : INX;
						lb[ZDIM] = quadrant.get_side(1) * (INX / 2);
						ub[XDIM] = lb[XDIM] + (INX / 2);
						ub[YDIM] = lb[YDIM] + 1;
						ub[ZDIM] = lb[ZDIM] + (INX / 2);
						break;
						case ZDIM:
						lb[XDIM] = quadrant.get_side(0) * (INX / 2);
						lb[YDIM] = quadrant.get_side(1) * (INX / 2);
						lb[ZDIM] = f.get_side() == geo::MINUS ? 0 : INX;
						ub[XDIM] = lb[XDIM] + (INX / 2);
						ub[YDIM] = lb[YDIM] + (INX / 2);
						ub[ZDIM] = lb[ZDIM] + 1;
						break;
					}
					grid_ptr->set_flux_restrict(GET(fdata), lb, ub, face_dim);
				}, "node_server::exchange_flux_corrections::set_flux_restrict"));
			}
		}
	}
	return hpx::when_all(std::move(futs)).then(
        hpx::annotated_function([](future<decltype(futs)> fout) {
		auto fin = GET(fout);
		for (auto &f : fin) {
			GET(f);
		}
	}, "node_server::exchange_flux_corrections::sync"));
	}, "node_server::set_flux_restrict")();
}

void node_server::begin_hydro_bounds(bool energy_only) {
	assert(local_hydro_readers == 0);
	exchange_interlevel_hydro_data();
	collect_hydro_boundaries(energy_only);
	send_hydro_amr_boundaries(energy_only);
	++hcycle;
}

void node_server::wait_for_hydro_readers() {
	// Publish to our children before waiting. A local neighbor may itself
	// need coarse data before it can finish copying this cycle's interior.
	// No later cycle can acknowledge a read until we publish its phase.
	if (local_hydro_readers) {
		hydro_reads_done.wait(local_hydro_readers);
		local_hydro_readers = 0;
	}
}

void node_server::all_hydro_bounds() {
	begin_hydro_bounds();
	wait_for_hydro_readers();
}

void node_server::energy_hydro_bounds() {
	begin_hydro_bounds(true);
	wait_for_hydro_readers();
}

void node_server::exchange_interlevel_hydro_data() {
  hpx::annotated_function([&]() {
    if (is_refined) {
      std::vector<real> outflow(opts().n_fields, ZERO);
      for (auto const &ci : geo::octant::full_set()) {
        auto data = GET(child_hydro_channels[ci].get_future(hcycle));
        grid_ptr->set_restrict(data, ci);
        integer fi = 0;
        for (auto i = data.end() - opts().n_fields; i != data.end(); ++i) {
          outflow[fi] += *i;
          ++fi;
        }
      }
      grid_ptr->set_outflows(std::move(outflow));
    }
    if (my_location.level() != 0) {
      parent.send_hydro_children(grid_ptr->get_restrict(), my_location.get_child_index(), hcycle);
    }
  }, "all_hydro_bounds::exchange_interlevel_hydro_data")();
}

void node_server::collect_hydro_boundaries(bool energy_only) {
  hpx::annotated_function([&]() {
	grid_ptr->clear_amr();
  const bool use_local_optimization = opts().optimize_local_communication;
  const bool leaf = !is_refined;
  const integer first_field = energy_only ? egas_i : 0;
  const integer end_field = energy_only ? egas_i + 1 : opts().n_fields;

  if (use_local_optimization)
    hydro_ready.signal(hydro_interior_phase());

  std::shared_ptr<node_server> local_parent;
  integer parent_offset = 0;
  for (auto const &dir : geo::direction::full_set()) {
    if (use_local_optimization && !neighbors[dir].empty() && neighbors[dir].is_local()) {
      auto direct_access = neighbors[dir].get_ptr().get();
      direct_access->hydro_ready.wait(hydro_interior_phase());
      const auto &uneighbor = direct_access->grid_ptr->U;

      std::array<integer, NDIM> lb_orig, ub_orig;
      std::array<integer, NDIM> lb_target, ub_target;
      for (integer field = first_field; field < end_field; ++field) {
        const auto width = energy_only ? grid::energy_width(leaf) : grid::field_bw[field];
        get_boundary_size(lb_orig, ub_orig, dir.flip(), INNER, INX, H_BW, width);
        get_boundary_size(lb_target, ub_target, dir, OUTER, INX, H_BW, width);
        for (integer i = 0; i < ub_target[XDIM] - lb_target[XDIM]; ++i) {
          for (integer j = 0; j < ub_target[YDIM] - lb_target[YDIM]; ++j) {
            std::copy_n(uneighbor[field].begin() + hindex(i + lb_orig[XDIM], j + lb_orig[YDIM], lb_orig[ZDIM]),
                ub_target[ZDIM] - lb_target[ZDIM],
                grid_ptr->U[field].begin() + hindex(i + lb_target[XDIM], j + lb_target[YDIM], lb_target[ZDIM]));
          }
        }
      }

      // Same-level links are reciprocal. Each peer owes us one copy too.
      direct_access->hydro_reads_done.signal();
      ++local_hydro_readers;
    } else if (use_local_optimization && neighbors[dir].empty() && parent.is_local() && my_location.level() != 0) {
      if (!local_parent) {
        local_parent = parent.get_ptr().get();
        local_parent->hydro_ready.wait(hydro_amr_phase());
        parent_offset = hindex(my_location.get_child_side(XDIM) * (INX / 2),
            my_location.get_child_side(YDIM) * (INX / 2), my_location.get_child_side(ZDIM) * (INX / 2));
      }
      std::array<integer, NDIM> lb, ub;
      grid::hydro_amr_bounds(lb, ub, dir, energy_only, grid_ptr->is_coarse.data());
      for (integer field = first_field; field < end_field; ++field) {
        for (integer i = lb[XDIM]; i < ub[XDIM]; ++i) {
          for (integer j = lb[YDIM]; j < ub[YDIM]; ++j) {
            std::copy_n(local_parent->grid_ptr->U[field].begin() + parent_offset + hindex(i, j, lb[ZDIM]),
                ub[ZDIM] - lb[ZDIM], grid_ptr->Ushad[field].begin() + hSindex(i, j, lb[ZDIM]));
          }
        }
      }
    } else if (!neighbors[dir].empty()) {
      auto bdata = grid_ptr->get_hydro_boundary(dir, energy_only, leaf_neighbors[dir]);
      neighbors[dir].send_hydro_boundary(std::move(bdata), dir.flip(), hcycle, leaf);
    }
  }
  if (local_parent)
    local_parent->hydro_reads_done.signal();

  if (my_location.level() != 0) {
    for (auto const &dir : geo::direction::full_set()) {
      const bool from_parent = neighbors[dir].empty();
      if (use_local_optimization && (from_parent ? parent : neighbors[dir]).is_local())
        continue;
      auto packet = GET(sibling_hydro_channels[dir].get_future(hcycle));
      if (from_parent) {
        grid_ptr->set_hydro_amr_boundary(packet.data, dir, energy_only);
      } else {
        leaf_neighbors[dir] = packet.sender_leaf;
        grid_ptr->set_hydro_boundary(packet.data, dir, energy_only);
      }
    }
  }

	amr_boundary_type kernel_type = opts().amr_boundary_kernel_type;
  hpx::annotated_function([&]() {
	if (kernel_type == AMR_LEGACY) {
		grid_ptr->complete_hydro_amr_boundary(energy_only);
	} else {
		std::array<double, NDIM> xmin;
		for (int dim = 0; dim < NDIM; dim++) {
			xmin[dim] = grid_ptr->X[dim][0];
		}
// CUDA implementation supports optional execution on GPU, hence we need to check if a stram is available
#ifdef OCTOTIGER_HAVE_CUDA
		bool avail = false;
		if (kernel_type == AMR_CUDA)
      avail = true;
			/* avail = stream_pool::interface_available<hpx::cuda::experimental::cuda_executor, */
			/* 		pool_strategy>(opts().max_gpu_executor_queue_length); */
		if (!avail) { // no stream is available or flag is turned off, proceed with CPU implementations
	#if defined __x86_64__ && defined OCTOTIGER_HAVE_VC
			complete_hydro_amr_boundary_vc(dx, energy_only, grid_ptr->Ushad, grid_ptr->is_coarse, xmin, grid_ptr->U);
	#else
			complete_hydro_amr_boundary_cpu(dx, energy_only, grid_ptr->Ushad, grid_ptr->is_coarse, xmin, grid_ptr->U);
	#endif
		} else { // Run on GPU
			launch_complete_hydro_amr_boundary_cuda(dx, energy_only, grid_ptr->Ushad,
			grid_ptr->is_coarse, xmin, grid_ptr->U);
		}
// None GPU build -> run on CPU
#else
	#if defined __x86_64__ && defined OCTOTIGER_HAVE_VC
		complete_hydro_amr_boundary_vc(dx, energy_only, grid_ptr->Ushad, grid_ptr->is_coarse, xmin, grid_ptr->U);
	#else
		complete_hydro_amr_boundary_cpu(dx, energy_only, grid_ptr->Ushad, grid_ptr->is_coarse, xmin, grid_ptr->U);
	#endif
#endif
	}
  }, "collect_hydro_boundaries::complete_hydro_amr_boundary")();
	for (auto &face : geo::face::full_set()) {
		if (my_location.is_physical_boundary(face)) {
			grid_ptr->set_physical_boundaries(face, current_time);
		}
	}
  }, "all_hydro_bounds::collect_hydro_boundaries")();
}

void node_server::send_hydro_amr_boundaries(bool energy_only) {
  hpx::annotated_function([&]() {
    if (is_refined) {
      const bool use_local_optimization = opts().optimize_local_communication;
      if (use_local_optimization)
        hydro_ready.signal(hydro_amr_phase());
      constexpr auto full_set = geo::octant::full_set();
      for (auto &ci : full_set) {
        const auto &flags = amr_flags[ci]; // does that nephew exist and need our values?
        for (auto &dir : geo::direction::full_set()) {
          if (flags[dir]) {
            if (use_local_optimization && children[ci].is_local()) {
              // A child acknowledges once, after copying all its coarse faces,
              // edges and corners, including data from adjacent octants.
              ++local_hydro_readers;
              break;
            }
            std::array<integer, NDIM> lb, ub;
            grid::hydro_amr_bounds(lb, ub, dir, energy_only);
            for (integer dim = 0; dim != NDIM; ++dim) {
              lb[dim] = lb[dim] + ci.get_side(dim) * (INX / 2);
              ub[dim] = ub[dim] + ci.get_side(dim) * (INX / 2);
            }
            auto data = grid_ptr->get_subset(lb, ub, energy_only);
            children[ci].send_hydro_amr_boundary(std::move(data), dir, hcycle);
          }
        }
      }
    }
  }, "all_hydro_bounds::send_hydro_amr_boundaries")();
}

template<class T>
typename std::enable_if<!std::numeric_limits<T>::is_integer, bool>::type almost_equal(T x, T y, int ulp) {
	// the machine epsilon has to be scaled to the magnitude of the values used
	// and multiplied by the desired precision in ULPs (units in the last place)
	return std::abs(x - y) < std::numeric_limits<T>::epsilon() * std::abs(x + y) * ulp
	// unless the result is subnormal
			|| std::abs(x - y) < std::numeric_limits<T>::min();
}

inline bool file_exists(const std::string &name) {
	struct stat buffer;
	return (stat(name.c_str(), &buffer) == 0);
}

void node_server::clear_family() {
	parent = me = hpx::invalid_id;
	std::fill(aunts.begin(), aunts.end(), hpx::invalid_id);
	std::fill(nieces.begin(), nieces.end(), 0);
	std::fill(neighbors.begin(), neighbors.end(), hpx::invalid_id);
}

integer child_index_to_quadrant_index(integer ci, integer dim) {
	integer index;
	if (dim == XDIM) {
		index = ci >> 1;
	} else if (dim == ZDIM) {
		index = ci & 0x3;
	} else {
		index = (ci & 1) | ((ci >> 1) & 0x2);
	}
	return index;
}

void node_server::static_initialize() {
	if (!static_initialized) {
		bool test = (static_initializing++ != 0) ? true : false;
		if (!test) {
			static_initialized = true;
		}
		while (!static_initialized) {
			hpx::this_thread::yield();
		}
	}
}

void node_server::initialize(real t, real rt) {
	for (auto const &dir : geo::direction::full_set()) {
		neighbor_signals[dir].signal();
	}
	gcycle = hcycle = rcycle = 0;
	step_num = 0;
	refinement_flag = 0;
	static_initialize();
	is_refined = false;
	neighbors.resize(geo::direction::count());
	nieces.resize(NFACE);
	current_time = t;
	rotational_time = rt;
	dx = TWO * grid::get_scaling_factor() / real(INX << my_location.level());
	for (auto &d : geo::dimension::full_set()) {
		xmin[d] = grid::get_scaling_factor() * my_location.x_location(d);
	}
	// A migrated node already owns its incoming grid. Bind all cached
	// state to that grid before the first boundary exchange.
	if (!grid_ptr) {
		if (current_time == ZERO && opts().restart_filename.empty()) {
			grid_ptr = std::make_shared<grid>(get_problem(), dx, xmin);
		} else {
			grid_ptr = std::make_shared<grid>(dx, xmin);
		}
	}
	if (opts().radiation) {
		rad_grid_ptr = grid_ptr->get_rad_grid();
		rad_grid_ptr->set_dx(dx);
	}
	if (my_location.level() == 0) {
		grid_ptr->set_root();
	}
	aunts.resize(NFACE);

}

node_server::~node_server() {
}

node_server::node_server(const node_location &loc, const node_client &parent_id, real t, real rt, std::size_t _step_num, std::size_t _hcycle,
		std::size_t _rcycle, std::size_t _gcycle) :
		my_location(loc), parent(parent_id) {
	initialize(t, rt);
	step_num = _step_num;
	gcycle = _gcycle;
	hcycle = _hcycle;
	rcycle = _rcycle;
}

node_server::node_server(const node_location &_my_location, integer _step_num, bool _is_refined, real _current_time, real _rotational_time,
		const std::array<integer, NCHILD> &_child_d, grid _grid, const std::vector<hpx::id_type> &_c, std::size_t _hcycle, std::size_t _rcycle,
		std::size_t _gcycle, integer position_) :
		my_location(_my_location), grid_ptr(std::make_shared<grid>(std::move(_grid))) {
	initialize(_current_time, _rotational_time);
	position = position_;
	hcycle = _hcycle;
	gcycle = _gcycle;
	rcycle = _rcycle;
	is_refined = _is_refined;
	step_num = _step_num;
	if (is_refined) {
		std::copy(_c.begin(), _c.end(), children.begin());
	}
	child_descendant_count = _child_d;
}

void node_server::compute_fmm(gsolve_type type, bool energy_account, bool aonly) {
	if (!opts().gravity) {
		return;
	}
#ifdef HPX_HAVE_APEX
  auto timer = apex::start("gravity_solver");
#endif

	future<void> parent_fut;
	if (energy_account) {
		grid_ptr->egas_to_etot();
	}
	multipole_pass_type m_out;
	m_out.first.resize(INX * INX * INX);
	m_out.second.resize(INX * INX * INX);

#ifdef HPX_HAVE_APEX
  auto step_1_timer = apex::start("gravity_solver_step1");
#endif
	for (auto const &dir : geo::direction::full_set()) {
		if (!neighbors[dir].empty()) {
			neighbor_signals[dir].wait();
		}
	}

	if (is_refined) {
		std::array<future<void>, geo::octant::count()> futs;
		integer index = 0;
		for (auto &ci : geo::octant::full_set()) {
			future<multipole_pass_type> m_in_future = child_gravity_channels[ci].get_future();

			futs[index++] = m_in_future.then(hpx::annotated_function([&m_out, ci](future<multipole_pass_type> &&fut) {
				const integer x0 = ci.get_side(XDIM) * INX / 2;
				const integer y0 = ci.get_side(YDIM) * INX / 2;
				const integer z0 = ci.get_side(ZDIM) * INX / 2;
				auto m_in = fut.get();
				for (integer i = 0; i != INX / 2; ++i) {
					for (integer j = 0; j != INX / 2; ++j) {
						for (integer k = 0; k != INX / 2; ++k) {
							const integer ii = i * INX * INX / 4 + j * INX / 2 + k;
							const integer io = (i + x0) * INX * INX + (j + y0) * INX + k + z0;
							m_out.first[io] = m_in.first[ii];
							m_out.second[io] = m_in.second[ii];
						}
					}
				}
			}, "node_server::compute_fmm::gather_from::child_gravity_channels"));
		}
		wait_all_and_propagate_exceptions(std::move(futs));
		m_out = grid_ptr->compute_multipoles(type, &m_out);
	} else {
		m_out = grid_ptr->compute_multipoles(type);
	}

	if (my_location.level() != 0) {
		parent.send_gravity_multipoles(std::move(m_out), my_location.get_child_index());
	}

	if (!aonly) {
		std::vector<future<void>> send_futs;
		for (auto const &dir : geo::direction::full_set()) {
			if (!neighbors[dir].empty()) {
				auto ndir = dir.flip();
				const bool is_monopole = !is_refined;
//             const auto gid = neighbors[dir].get_gid();
				const bool is_local = neighbors[dir].is_local();
				auto data = grid_ptr->get_gravity_boundary(dir, is_local);
				if (is_local) {
					data.local_semaphore = &neighbor_signals[dir];
				} else {
					neighbor_signals[dir].signal();
					data.local_semaphore = nullptr;
				}
				neighbors[dir].send_gravity_boundary(std::move(data), ndir, is_monopole, gcycle);
			}
		}
	}

	/****************************************************************************/
	// data managemenet for old and new version of interaction computation
	// all neighbors and placeholder for yourself
	bool contains_multipole = false;
	std::vector<neighbor_gravity_type> all_neighbor_interaction_data;
	for (geo::direction const &dir : geo::direction::full_set()) {
		if (!neighbors[dir].empty()) {
			all_neighbor_interaction_data.push_back(neighbor_gravity_channels[dir].get_future(gcycle).get());
			if (!all_neighbor_interaction_data[dir].is_monopole)
				contains_multipole = true;
		} else {
			all_neighbor_interaction_data.emplace_back();
		}
	}

	std::array<bool, geo::direction::count()> is_direction_empty;
	for (geo::direction const &dir : geo::direction::full_set()) {
		if (neighbors[dir].empty()) {
			is_direction_empty[dir] = true;
		} else {
			is_direction_empty[dir] = false;
		}
	}
#ifdef HPX_HAVE_APEX
  apex::stop(step_1_timer);
#endif

	/* new-style interaction calculation */

	// Get all input structures we need as input
	std::vector<multipole> &M_ptr = grid_ptr->get_M();
	std::vector<real> &mon_ptr = grid_ptr->get_mon();
	std::vector<std::shared_ptr<std::vector<space_vector>>> &com_ptr = grid_ptr->get_com_ptr();

	// initialize to zero
	std::vector<expansion> &L = grid_ptr->get_L();
	std::vector<space_vector> &L_c = grid_ptr->get_L_c();
	std::fill(std::begin(L), std::end(L), ZERO);
	std::fill(std::begin(L_c), std::end(L_c), ZERO);

	// Check if we are a multipole
#ifdef HPX_HAVE_APEX
  auto step_2_timer = apex::start("gravity_solver_step2");
#endif
	if (!grid_ptr->get_leaf()) {
		// Input structure, needed for multipole-monopole interactions
		std::array<real, NDIM> Xbase = {
		grid_ptr->get_X()[0][hindex(H_BW, H_BW, H_BW)],
		grid_ptr->get_X()[1][hindex(H_BW, H_BW, H_BW)],
		grid_ptr->get_X()[2][hindex(H_BW, H_BW, H_BW)] };
		octotiger::fmm::multipole_interactions::multipole_kernel_interface(mon_ptr, M_ptr, com_ptr,
		all_neighbor_interaction_data, type, grid_ptr->get_dx(),
		is_direction_empty, Xbase, grid_ptr, grid_ptr->get_root());
	} else { // ... we are a monopole
		octotiger::fmm::monopole_interactions::monopole_kernel_interface(mon_ptr, com_ptr, all_neighbor_interaction_data, type,
		grid_ptr->get_dx(), is_direction_empty, grid_ptr, contains_multipole);
	}
#ifdef HPX_HAVE_APEX
  apex::stop(step_2_timer);
#endif

	/* old-style interaction calculation
	// computes inner interactions
	grid_ptr->compute_interactions(type);
	// waits for boundary data and then computes boundary interactions
	for (auto const &dir : geo::direction::full_set()) {
		if (!is_direction_empty[dir]) {
			neighbor_gravity_type &neighbor_data = all_neighbor_interaction_data[dir];
			grid_ptr->compute_boundary_interactions(type, neighbor_data.direction, neighbor_data.is_monopole, neighbor_data.data);
		}
	} */

	/**************************************************************************/
	// now that all boundary information has been processed, signal all non-empty neighbors
	// note that this was done before during boundary calculations
#ifdef HPX_HAVE_APEX
  auto step_3_timer = apex::start("gravity_solver_step3");
#endif
	for (auto const &dir : geo::direction::full_set()) {

		if (!neighbors[dir].empty()) {
			neighbor_gravity_type &neighbor_data = all_neighbor_interaction_data[dir];
			if (neighbor_data.data.local_semaphore != nullptr) {
				neighbor_data.data.local_semaphore->signal();
			}
		}
	}
	/***************************************************************************/

	expansion_pass_type l_in;
	if (my_location.level() != 0) {
		l_in = parent_gravity_channel.get_future().get();
	}
	const expansion_pass_type ltmp = grid_ptr->compute_expansions(type, my_location.level() == 0 ? nullptr : &l_in);

	if (is_refined) {
		for (auto const &ci : geo::octant::full_set()) {
			expansion_pass_type l_out;
			l_out.first.resize(INX * INX * INX / NCHILD);
			if (type == RHO) {
				l_out.second.resize(INX * INX * INX / NCHILD);
			}
			const integer x0 = ci.get_side(XDIM) * INX / 2;
			const integer y0 = ci.get_side(YDIM) * INX / 2;
			const integer z0 = ci.get_side(ZDIM) * INX / 2;
			for (integer i = 0; i != INX / 2; ++i) {
				for (integer j = 0; j != INX / 2; ++j) {
					for (integer k = 0; k != INX / 2; ++k) {
						const integer io = i * INX * INX / 4 + j * INX / 2 + k;
						const integer ii = (i + x0) * INX * INX + (j + y0) * INX + k + z0;
						l_out.first[io] = ltmp.first[ii];
						if (type == RHO) {
							l_out.second[io] = ltmp.second[ii];
						}
					}
				}
			}
			children[ci].send_gravity_expansions(std::move(l_out));
		}
	}
#ifdef HPX_HAVE_APEX
  apex::stop(step_3_timer);
#endif

	if (energy_account) {
		grid_ptr->etot_to_egas();
	}
	++gcycle;
#ifdef HPX_HAVE_APEX
  apex::stop(timer);
#endif
}

void node_server::report_timing() {
	timings_.report("...");
}

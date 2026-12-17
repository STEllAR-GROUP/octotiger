//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <algorithm>
#include <array>
#include <exception>
#include <iostream>
#include <mutex>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include <hpx/include/future.hpp>
#include <hpx/modules/threading_base.hpp>
#ifdef OCTOTIGER_HAVE_RADIATION_CUDA
#include <hpx/threading/thread.hpp>
#endif

#include "octotiger/defs.hpp"
#include "octotiger/grid.hpp"
#include "octotiger/grid_scf.hpp"
#include "octotiger/node_server.hpp"
#include "octotiger/options.hpp"
#include "octotiger/radiation/implicit.hpp"
#include "octotiger/radiation/kernel_interface.hpp"
#include "octotiger/radiation/opacities.hpp"
#include "octotiger/radiation/rad_grid.hpp"
#include "octotiger/radiation/transport.hpp"
#include "octotiger/real.hpp"
#include "octotiger/roe.hpp"
#include "octotiger/space_vector.hpp"
#include "octotiger/unitiger/util.hpp"

#if !defined(HPX_COMPUTE_DEVICE_CODE)

using real = double;

std::unordered_map<std::string, int> rad_grid::str_to_index;
std::unordered_map<int, std::string> rad_grid::index_to_str;

void rad_grid::static_init() {
	str_to_index["er"] = er_i;
	str_to_index["fx"] = fx_i;
	str_to_index["fy"] = fy_i;
	str_to_index["fz"] = fz_i;
	for (const auto &s : str_to_index) {
		index_to_str[s.second] = s.first;
	}
}

std::vector<std::string> rad_grid::get_field_names() {
	std::vector < std::string > rc;
	for (auto i : str_to_index) {
		rc.push_back(i.first);
	}
	return rc;
}

void rad_grid::set(const std::string name, real *data) {
	auto iter = str_to_index.find(name);
	real eunit = opts().problem == MARSHAK ? 1 : opts().code_to_g / std::pow(opts().code_to_s, 2) / opts().code_to_cm;
	real funit = opts().problem == MARSHAK ? 1 : eunit * opts().code_to_cm / opts().code_to_s;
	if (iter != str_to_index.end()) {
		int f = iter->second;
		int jjj = 0;
		for (int i = 0; i < INX; i++) {
			for (int j = 0; j < INX; j++) {
				for (int k = 0; k < INX; k++) {
					const int iii = rindex(k + RAD_BW, j + RAD_BW, i + RAD_BW);
					data[jjj] /= f == er_i ? eunit : funit;
					U[f][iii] = data[jjj];
					jjj++;
				}
			}
		}
	}

}

std::vector<silo_var_t> rad_grid::var_data() const {
	std::vector < silo_var_t > s;
	real eunit = opts().problem == MARSHAK ? 1 : opts().code_to_g / std::pow(opts().code_to_s, 2) / opts().code_to_cm;
	real funit = opts().problem == MARSHAK ? 1 : eunit * opts().code_to_cm / opts().code_to_s;
	for (auto l : str_to_index) {
		const int f = l.second;
		std::string this_name = l.first;
		int jjj = 0;
		silo_var_t this_s(this_name);
		for (int i = 0; i < INX; i++) {
			for (int j = 0; j < INX; j++) {
				for (int k = 0; k < INX; k++) {
					const int iii = rindex(k + RAD_BW, j + RAD_BW, i + RAD_BW);
					this_s(jjj) = U[f][iii];
					this_s(jjj) *= f == er_i ? eunit : funit;
					this_s.set_range(this_s(jjj));
					jjj++;
				}
			}
		}
		s.push_back(std::move(this_s));
	}
	return std::move(s);
}

constexpr auto _0 = real(0);
constexpr auto _1 = real(1);
constexpr auto _2 = real(2);
constexpr auto _3 = real(3);
constexpr auto _4 = real(4);
constexpr auto _5 = real(5);

using set_rad_grid_action_type = node_server::set_rad_grid_action;
HPX_REGISTER_ACTION(set_rad_grid_action_type);

hpx::future<void> node_client::set_rad_grid(std::vector<real> &&g) const {
	return hpx::async<typename node_server::set_rad_grid_action>(get_unmanaged_gid(), std::move(g));
}

void node_server::set_rad_grid(const std::vector<real> &data) {
	rad_grid_ptr->set_prolong(data);
}

using send_rad_boundary_action_type = node_server::send_rad_boundary_action;
HPX_REGISTER_ACTION(send_rad_boundary_action_type);

using send_rad_flux_correct_action_type = node_server::send_rad_flux_correct_action;
HPX_REGISTER_ACTION(send_rad_flux_correct_action_type);

void node_client::send_rad_flux_correct(std::vector<real> &&data, const geo::face &face, const geo::octant &ci) const {
	hpx::apply<typename node_server::send_rad_flux_correct_action>(get_unmanaged_gid(), std::move(data), face, ci);
}

void node_server::recv_rad_flux_correct(std::vector<real> &&data, const geo::face &face, const geo::octant &ci) {
	const geo::quadrant index(ci, face.get_dimension());
	niece_rad_channels[face][index].set_value(std::move(data));
}

void node_client::send_rad_boundary(std::vector<real> &&data, const geo::direction &dir, std::size_t cycle) const {
	hpx::apply<typename node_server::send_rad_boundary_action>(get_gid(), std::move(data), dir, cycle);
}

void node_server::recv_rad_boundary(std::vector<real> &&bdata, const geo::direction &dir, std::size_t cycle) {
	sibling_rad_type tmp;
	tmp.data = std::move(bdata);
	tmp.direction = dir;
	sibling_rad_channels[dir].set_value(std::move(tmp), cycle);
}

using send_rad_children_action_type = node_server::send_rad_children_action;
HPX_REGISTER_ACTION(send_rad_children_action_type);

void node_server::recv_rad_children(std::vector<real> &&data, const geo::octant &ci, std::size_t cycle) {
	child_rad_channels[ci].set_value(std::move(data), cycle);
}

void node_client::send_rad_children(std::vector<real> &&data, const geo::octant &ci, std::size_t cycle) const {
	hpx::apply<typename node_server::send_rad_children_action>(get_unmanaged_gid(), std::move(data), ci, cycle);
}

void rad_grid::rad_imp(std::vector<real> &egas, std::vector<real> &tau, std::vector<real> &sx, std::vector<real> &sy,
		std::vector<real> &sz, std::vector<real> const &rho, real dt, bool predictor, bool use_tracer) {
	PROFILE();
	integer const d = H_BW - RAD_BW;
	if (static_radiation(opts().problem)) {
		return radiation_static::exchange(U, rho, egas, tau, dt, predictor);
	}
	// Retardation affects transport only. The implicit solve exchanges F/c^2.
	real const clightinv = INVERSE(physcon().c);
	real const fgamma = grid::get_fgamma();
	octotiger::radiation::radiation_kernel<er_i, fx_i, fy_i, fz_i>(
		d, rho, sx, sy, sz, egas, tau, fgamma, U, mmw, X_spc, Z_spc, dt, clightinv, predictor, use_tracer);
}

void rad_grid::set_dx(real _dx) {
	dx = _dx;
}

void rad_grid::set_X(const std::vector<std::vector<real>> &x) {
	// Only x and y enter the normal grid velocity at face centers.
	for (integer i = 0; i < INX; ++i) {
		X[0][i] = x[0][hindex(H_BW + i, H_BW, H_BW)];
		X[1][i] = x[1][hindex(H_BW, H_BW + i, H_BW)];
	}
}

// Keep the gas Riemann speeds. A trapped radiation field also raises
// the acoustic speed of the coupled fluid (Skinner & Ostriker 2013, eq. 29).
// Weight only the timestep contribution by the trapped fraction of
// Rosdahl & Teyssier 2015, eq. 50. A free beam is still transported at c.
void rad_grid::limit_hydro_timestep(timestep_t& step, const std::vector<std::vector<safe_real>>& gas,
		const std::vector<std::vector<safe_real>>& position, real width, real omega) const {
	const real gamma = grid::get_fgamma();
	const bool wd = opts().eos == WD;
	integer winner = -1;
	for (integer i = 0; i < INX; ++i) {
		for (integer j = 0; j < INX; ++j) {
			for (integer k = 0; k < INX; ++k) {
				const auto h = hindex(i + H_BW, j + H_BW, k + H_BW);
				const auto r = rindex(i + RAD_BW, j + RAD_BW, k + RAD_BW);
				const real rho = gas[rho_i][h], inv = INVERSE(rho);
				const real vx = gas[sx_i][h] * inv;
				const real vy = gas[sy_i][h] * inv;
				const real vz = gas[sz_i][h] * inv;
				const real speed[] = {std::abs(vx + omega * position[1][h]),
					std::abs(vy - omega * position[0][h]), std::abs(vz)};
				const real v = std::max({speed[0], speed[1], speed[2]});
				const real energy = gas[egas_i][h];
				const real raw = octotiger::radiation::detail::raw_thermal_energy(rho, vx, vy, vz, energy);
				// Hydro primitives and the source opacity have different dual-energy switches.
				const bool tracer = raw <= energy * de_switch1;
				const real heat = tracer ? std::pow(gas[tau_i][h], gamma) : raw;
				const real cs2 = wd ? sqr(ztwd_sound_speed(rho, heat)) : gamma * (gamma - 1.) * heat * inv;
				const real cr2 = (4. / 9.) * U[er_i][r] * inv;
				// Even complete trapping cannot constrain this block in most cells.
				if (step.a >= v && cs2 + cr2 <= sqr(step.a - v)) continue;
				const real source_heat = raw < energy * de_switch2 ?
					(tracer ? heat : std::pow(gas[tau_i][h], gamma)) : raw;
				real mu, hydrogen, metals;
				mean_ion_weight(gas, h, mu, hydrogen, metals);
				const real depth = width * kappa_R(rho, source_heat, mu, hydrogen, metals);
				const real trapped = depth > 0. ? std::exp((-2. / 3.) / depth) : 0.;
				const real bound = v + std::sqrt(cs2 + trapped * cr2);
				if (bound > step.a) {
					step.a = bound;
					step.dim = v == speed[0] ? 0 : v == speed[1] ? 1 : 2;
					winner = h;
				}
			}
		}
	}
	if (winner >= 0) {
		// This bound is cell centered. Report the same state on both sides.
		step.x = position[0][winner];
		step.y = position[1][winner];
		step.z = position[2][winner];
		// A stationary cold block can have no gas face winner and empty vectors.
		step.ul = {gas[rho_i][winner], gas[egas_i][winner], gas[tau_i][winner], 0.,
			gas[sx_i][winner], gas[sy_i][winner], gas[sz_i][winner]};
		step.ur = step.ul;
	}
}

void rad_grid::compute_mmw(const std::vector<std::vector<safe_real>> &U) {
	// Only interior cells enter the material solve. SCF leaves may not
	// have populated hydro ghosts until their next boundary exchange.
	mmw.resize(RAD_N3);
	X_spc.resize(RAD_N3);
	Z_spc.resize(RAD_N3);
	for (integer i = RAD_BW; i != RAD_NX - RAD_BW; ++i) {
		for (integer j = RAD_BW; j != RAD_NX - RAD_BW; ++j) {
			for (integer k = RAD_BW; k != RAD_NX - RAD_BW; ++k) {
				const integer d = H_BW - RAD_BW;
				const integer iiir = rindex(i, j, k);
				const integer iiih = hindex(i + d, j + d, k + d);
				mean_ion_weight(U, iiih, mmw[iiir], X_spc[iiir], Z_spc[iiir]);
			}
		}
	}

}

real* rad_grid::begin_tau_exchange(bool covered) {
	if (!cell_tau) {
		cell_tau.reset(new real[RAD_N3]);
#ifndef NDEBUG
		std::fill_n(cell_tau.get(), RAD_N3, std::numeric_limits<real>::signaling_NaN());
#endif
	}
	is_covered = covered;
	exchange_tau = true;
	return cell_tau.get();
}

void node_server::compute_radiation(real dt, real omega) {
	auto& rgrid = *rad_grid_ptr;
	rgrid.set_dx(grid_ptr->get_dx());
	rgrid.set_X(grid_ptr->get_X());
	// Covered cells receive restricted moments at every stage. Their
	// averaged gas energies do not represent a local material temperature.
	const bool couple = opts().rad_implicit && !is_refined;
	bool reflux = false;
	for (const auto& f : geo::face::full_set())
		reflux |= !aunts[f].empty() || nieces[f] == 1;
	const bool pulse = opts().problem == RADIATION_GAUSSIAN_PULSE;
	const bool variable_depth = opts().rad_implicit && opts().problem != MARSHAK && !pulse;
	const real uniform_chi = couple && !variable_depth ?
		(pulse ? radiation_static::gaussian_chi : MARSHAK_OPAC) : 0.;
	if (couple && !static_radiation(opts().problem)) {
		rgrid.compute_mmw(grid_ptr->U);
	}
	const real half_width = grid::get_scaling_factor();
	const real min_dx = TWO * half_width / real(INX << opts().max_level);
	const real clight = physcon().c / opts().clight_retard;
	const real speed = clight + std::abs(omega) * half_width;
	const real max_dt = min_dx / speed * opts().rad_cfl;
	const real ns = std::ceil(dt * INVERSE(max_dt));
	if (!(ns >= 0.0 && ns <= std::numeric_limits<int>::max())) {
		throw std::runtime_error("Invalid number of radiation substeps");
	}
	const integer nsteps = std::max(int(ns), 1);
	const real this_dt = dt * INVERSE(real(nsteps));
	auto &egas = grid_ptr->get_field(egas_i);
	const auto &rho = grid_ptr->get_field(rho_i);
	auto &tau = grid_ptr->get_field(tau_i);
	auto &sx = grid_ptr->get_field(sx_i);
	auto &sy = grid_ptr->get_field(sy_i);
	auto &sz = grid_ptr->get_field(sz_i);

	// A leaf intersects at most one of the eight source cells except
	// at level zero. Determine the small source box once per hydro step.
	std::array<int, NDIM> first, last;
	bool inject = !is_refined && opts().problem == ENSMAN_HEATING;
	if (inject) {
		const auto& x = grid_ptr->get_X();
		for (int d = 0; d < NDIM; ++d) {
			const auto start = hindex(H_BW, H_BW, H_BW);
			first[d] = INX;
			last[d] = 0;
			for (int i = 0; i < INX; ++i) {
				if (std::abs(x[d][start + H_DN[d] * i]) < rgrid.dx) {
					first[d] = std::min(first[d], i);
					last[d] = i + 1;
				}
			}
			inject &= first[d] < last[d];
		}
	}
	if (my_location.level() == 0) {
		printf("M1 CFL dt=%.17g signal=%.17g min_dx=%.17g omega=%.17g c=%.17g substeps=%d sub_dt=%.17g\n",
			dt, dt_.a, min_dx, omega, clight, int(nsteps), this_dt);
	}
	for (integer step = 0; step != nsteps; ++step) {

		// Freeze the face dissipation for this substep. Exchange only the
		// single adjacent opacity layer in the first moment exchange.
		real* depths = nullptr;
		if (variable_depth) {
			auto* t = rgrid.begin_tau_exchange(is_refined);
			if (couple) {
				depths = t;
				const real gamma = grid::get_fgamma();
				constexpr integer lo = RAD_BW, hi = RAD_BW + INX;
				for (integer i = lo; i < hi; ++i) {
					for (integer j = lo; j < hi; ++j) {
						for (integer k = lo; k < hi; ++k) {
							constexpr integer d = H_BW - RAD_BW;
							const auto h = hindex(i + d, j + d, k + d);
							const auto r = rindex(i, j, k);
							if (ensman_sphere(opts().problem)) {
								t[r] = rgrid.dx * radiation_static::sphere_extinction(rho[h]);
								continue;
							}
							const real inv = INVERSE(rho[h]);
							const real heat = octotiger::radiation::detail::thermal_energy(rho[h],
								sx[h] * inv, sy[h] * inv, sz[h] * inv, egas[h], tau[h], gamma, step != 0);
							t[r] = rgrid.dx * kappa_R(rho[h], heat, rgrid.mmw[r], rgrid.X_spc[r], rgrid.Z_spc[r]);
						}
					}
				}
				// Constant extrapolation at physical boundaries and on the coarse
				// side of reflux. Neighbor packets overwrite the other faces.
				for (integer i = lo; i < hi; ++i) {
					for (integer j = lo; j < hi; ++j) {
						t[rindex(lo-1,i,j)] = t[rindex(lo,i,j)];
						t[rindex(hi,i,j)] = t[rindex(hi-1,i,j)];
						t[rindex(i,lo-1,j)] = t[rindex(i,lo,j)];
						t[rindex(i,hi,j)] = t[rindex(i,hi-1,j)];
						t[rindex(i,j,lo-1)] = t[rindex(i,j,lo)];
						t[rindex(i,j,hi)] = t[rindex(i,j,hi-1)];
					}
				}
			}
		}

		// PD-ARS (epsilon=0), He et al. 2024, eqs. 28-29. I_h denotes
		// a local backward Euler solve. T includes AMR flux correction.
		// Y = I_h(U + h T(U)), U' = I_{h/2}((U + Y + h T(Y))/2).
		for (int stage = 0; stage < 2; ++stage) {
			const bool predictor = stage == 0;
			const real beta = predictor ? 1.0 : 0.5;
			all_rad_bounds(rad_grid::stage_time(current_time - dt, this_dt, step, stage));
			if (predictor) rgrid.end_tau_exchange();
			// Every stage and the final exchange replace covered interiors
			// from the children. Keep all moment and depth communications.
			if (is_refined && !reflux) continue;
			if (predictor) rgrid.store();
			rgrid.compute_flux(omega, uniform_chi, depths, this_dt);
			if (reflux) GET(exchange_rad_flux_corrections());
			rgrid.advance(this_dt, beta);
			if (inject) {
				const real gain = beta * this_dt * radiation_static::heating_source(rgrid.dx);
				for (int i = first[0]; i < last[0]; ++i)
					for (int j = first[1]; j < last[1]; ++j)
						for (int k = first[2]; k < last[2]; ++k)
							rgrid.U[rad_grid::er_i][rindex(i + RAD_BW, j + RAD_BW, k + RAD_BW)] += gain;
			}
			if (couple) {
				rgrid.rad_imp(egas, tau, sx, sy, sz, rho, beta * this_dt, predictor, !predictor || step != 0);
			}
		}
	}
	all_rad_bounds(current_time);
}

template<class T>
T minmod(T a, T b) {
	return (std::copysign(0.5, a) + std::copysign(0.5, b)) * std::min(std::abs(a), std::abs(b));
}

void rad_grid::allocate() {
#ifndef NDEBUG
	for (auto& axis : X) axis.fill(std::numeric_limits<real>::signaling_NaN());
#endif
	U0.reset(new interior_field[NRF]);
	U.resize(NRF);
	for (integer f = 0; f != NRF; ++f) {
#ifndef NDEBUG
		U0[f].fill(std::numeric_limits<real>::signaling_NaN());
#endif
		U[f].resize(RAD_N3);
	}
}

void rad_grid::store() {
	for (integer f = 0; f != NRF; ++f) {
		for (integer i = 0; i < INX; ++i) {
			for (integer j = 0; j < INX; ++j) {
				std::copy_n(U[f].data() + rindex(i + RAD_BW, j + RAD_BW, RAD_BW), INX,
					U0[f].data() + gindex(i, j, 0));
			}
		}
	}
}

void rad_grid::restore() {
	for (integer f = 0; f != NRF; ++f) {
		for (integer i = 0; i < INX; ++i) {
			for (integer j = 0; j < INX; ++j) {
				std::copy_n(U0[f].data() + gindex(i, j, 0), INX,
					U[f].data() + rindex(i + RAD_BW, j + RAD_BW, RAD_BW));
			}
		}
	}
}

void rad_grid::sanity_check() {
	for (integer xi = RAD_BW; xi != RAD_NX - RAD_BW; ++xi) {
		for (integer yi = RAD_BW; yi != RAD_NX - RAD_BW; ++yi) {
			for (integer zi = RAD_BW; zi != RAD_NX - RAD_BW; ++zi) {
				const integer iiir = rindex(xi, yi, zi);
				if (U[er_i][iiir] <= 0.0) {
					printf("INSANE\n");
					//		printf("%e %i %i %i\n", U[er_i][iiir], xi, yi, zi);
					abort();
				}
			}
		}
	}
}

#ifdef OCTOTIGER_HAVE_RADIATION_CUDA
namespace {
// Eager aggregation as in the hydro GPU executor. Two workers per locality
// can overlap transfers and kernels. Additional HPX tasks lend their block
// until completion, so no copies of the host fields or waiting for a full
// batch are needed. Each active driver owns one CUDA stream and buffer.
class transport_queue {
	using block = octotiger::radiation::transport_block;
	struct request {
		const block* data;
		hpx::promise<void> ready;
		request* next;
	};
	std::mutex mutex;
	request* head = nullptr;
	request* tail = nullptr;
	bool active[2] = {};

public:
	void submit(const block& b, int limit) {
		using namespace octotiger::radiation;
		std::unique_lock<std::mutex> lock(mutex);
		if (active[0] && active[1]) {
			// The queued request borrows this stack until the driver signals it.
			hpx::this_thread::disable_interruption guard;
			request item{&b, {}, nullptr};
			auto done = item.ready.get_future();
			if (tail) tail->next = &item;
			else head = &item;
			tail = &item;
			lock.unlock();
			done.get();
			return;
		}
		const int driver = active[0] ? 1 : 0;
		active[driver] = true;
		lock.unlock();
		std::exception_ptr failure;
		try {
			const block* first = &b;
			cuda_transport_batch(&first, 1, driver);
		} catch (...) {
			failure = std::current_exception();
		}
		for (;;) {
			request* jobs[cuda_transport_limit];
			const block* blocks[cuda_transport_limit];
			lock.lock();
			if (!head) {
				active[driver] = false;
				break;
			}
			int count = 0;
			while (head && count < limit) {
				jobs[count] = head;
				blocks[count++] = head->data;
				head = head->next;
			}
			if (!head) tail = nullptr;
			lock.unlock();
			std::exception_ptr error;
			try {
				cuda_transport_batch(blocks, count, driver);
			} catch (...) {
				error = std::current_exception();
			}
			for (int i = 0; i < count; ++i) {
				// The submitting task can return as soon as it is signaled.
				auto ready = std::move(jobs[i]->ready);
				if (error) ready.set_exception(error);
				else ready.set_value();
			}
		}
		lock.unlock();
		if (failure) std::rethrow_exception(failure);
	}
};
} // namespace
#endif

void rad_grid::compute_flux(real omega, real uniform_chi, const real* depths, real dt) {
	PROFILE();
	const auto c = physcon().c / opts().clight_retard;
	if (!flux) {
		flux.reset(new face_fields[NDIM]);
#ifndef NDEBUG
		for (int d = 0; d < NDIM; ++d)
			for (auto& field : flux[d]) field.fill(std::numeric_limits<real>::signaling_NaN());
#endif
	}
	octotiger::radiation::transport_block b;
	for (int d = 0; d < NDIM; ++d) {
		for (int f = 0; f < NRF; ++f) {
			b.flux[d][f] = flux[d][f].data();
		}
	}
	for (int f = 0; f < NRF; ++f) b.u[f] = U[f].data();
	b.tau = depths;
	b.uniform_tau = uniform_chi * dx;
	b.x[0] = X[0].data();
	b.x[1] = X[1].data();
	b.omega = omega;
	b.c = c;
	// The corrector averages a full Euler step with the stored state.
	b.packet_speed = dt > 0. ? dx / (NDIM * dt) : 0.;
#ifdef OCTOTIGER_HAVE_RADIATION_CUDA
	if (opts().rad_kernel == "cuda") {
		using namespace octotiger::radiation;
		if (opts().max_kernels_fused > 1) {
			// Uniform and variable-depth inputs have different byte strides.
			static transport_queue queues[2];
			queues[depths != nullptr].submit(b,
				std::min<std::size_t>(opts().max_kernels_fused, cuda_transport_limit));
		} else {
			cuda_transport(b);
		}
		return;
	}
#endif
	if (opts().rad_kernel == "simd") {
		octotiger::radiation::simd_transport(b);
	} else {
		octotiger::radiation::scalar_transport(b);
	}
}

void rad_grid::change_units(real m, real l, real t, real k) {
	const real l2 = l * l;
	const real t2 = t * t;
	const real t2inv = 1.0 * INVERSE(t2);
	const real tinv = 1.0 * INVERSE(t);
	const real l3 = l2 * l;
	const real l3inv = 1.0 * INVERSE(l3);
	for (integer i = 0; i != RAD_N3; ++i) {
		U[er_i][i] *= (m * l2 * t2inv) * l3inv;
		U[fx_i][i] *= tinv * (m * t2inv);
		U[fy_i][i] *= tinv * (m * t2inv);
		U[fz_i][i] *= tinv * (m * t2inv);
	}
}

void rad_grid::advance(real dt, real beta) {
	const real l = dt * INVERSE(dx);
	constexpr integer stride[] = { INX * INX, INX, 1 };
	for (integer f = 0; f != NRF; ++f) {
		for (integer xi = RAD_BW; xi != RAD_NX - RAD_BW; ++xi) {
			for (integer yi = RAD_BW; yi != RAD_NX - RAD_BW; ++yi) {
				for (integer zi = RAD_BW; zi != RAD_NX - RAD_BW; ++zi) {
					const integer iii = rindex(xi, yi, zi);
					const real &u0 = U0[f][gindex(xi - RAD_BW, yi - RAD_BW, zi - RAD_BW)];
					real u1 = U[f][iii];
					for (integer d = 0; d != NDIM; ++d) {
						const auto a = octotiger::radiation::face_index(INX, d, xi - RAD_BW, yi - RAD_BW, zi - RAD_BW);
						u1 -= l * (flux[d][f][a + stride[d]] - flux[d][f][a]);
					}
					U[f][iii] = u0 * (1.0 - beta) + beta * u1;
				}
			}
		}
	}
}

void rad_grid::set_physical_boundaries(geo::face face, real t) {
	if (radiation_shock(opts().problem)) {
		return radiation_shock_rad_boundary(U, face);
	}
	if (opts().problem == RADIATION_GAUSSIAN_PULSE) {
		return radiation_static::reflect(U, face);
	}
	if (face == geo::FXM && opts().problem == MARSHAK) {
		// The incident wave is uniform across the entire x-minus face.
		real energy = 1.0e-10;
		real flux = ZERO;
		if (t > ZERO) {
			const auto u = marshak_wave_analytic(-opts().xscale, 0, 0, t);
			energy = std::max(u[opts().n_fields + er_i], energy);
			flux = u[opts().n_fields + fx_i];

			// At early times the diffusion solution can exceed the M1 flux
			// limit. Preserve the Marshak incident current (c E + 2 Fx) / 4
			// while imposing the free-streaming limit Fx = transport_speed E.
			const real c = physcon().c;
			const real transport_speed = c / opts().clight_retard;
			if (flux > transport_speed * energy) {
				energy = (c * energy + TWO * flux) / (c + TWO * transport_speed);
				flux = transport_speed * energy;
			}
		}

		// The x-minus ghost planes are contiguous.
		constexpr integer count = RAD_BW * DX;
		std::fill_n(U[er_i].begin(), count, energy);
		std::fill_n(U[fx_i].begin(), count, flux);
		std::fill_n(U[fy_i].begin(), count, ZERO);
		std::fill_n(U[fz_i].begin(), count, ZERO);
		return;
	}

	for (integer i = 0; i != RAD_NX; ++i) {
		for (integer j = 0; j != RAD_NX; ++j) {
			for (integer k = 0; k != RAD_BW; ++k) {
				integer iii1, iii0;
				switch (face) {
				case 0:
					iii1 = rindex(k, i, j);
					iii0 = rindex(RAD_BW, i, j);
					break;
				case 1:
					iii1 = rindex(RAD_NX - 1 - k, i, j);
					iii0 = rindex(RAD_NX - 1 - RAD_BW, i, j);
					break;
				case 2:
					iii1 = rindex(i, k, j);
					iii0 = rindex(i, RAD_BW, j);
					break;
				case 3:
					iii1 = rindex(i, RAD_NX - 1 - k, j);
					iii0 = rindex(i, RAD_NX - 1 - RAD_BW, j);
					break;
				case 4:
					iii1 = rindex(i, j, k);
					iii0 = rindex(i, j, RAD_BW);
					break;
				case 5:
				default:
					iii1 = rindex(i, j, RAD_NX - 1 - k);
					iii0 = rindex(i, j, RAD_NX - 1 - RAD_BW);
				}
				for (integer f = 0; f != NRF; ++f) {
					U[f][iii1] = U[f][iii0];
				}
				switch (face) {
				case 0:
					U[fx_i][iii1] = std::min(U[fx_i][iii1], 0.0);
					break;
				case 1:
					U[fx_i][iii1] = std::max(U[fx_i][iii1], 0.0);
					break;
				case 2:
					U[fy_i][iii1] = std::min(U[fy_i][iii1], 0.0);
					break;
				case 3:
					U[fy_i][iii1] = std::max(U[fy_i][iii1], 0.0);
					break;
				case 4:
					U[fz_i][iii1] = std::min(U[fz_i][iii1], 0.0);
					break;
				case 5:
					U[fz_i][iii1] = std::max(U[fz_i][iii1], 0.0);
					break;
				}
			}
		}
	}
}

hpx::future<void> node_server::exchange_rad_flux_corrections() {
	const geo::octant ci = my_location.get_child_index();
	constexpr auto full_set = geo::face::full_set();
	for (auto &f : full_set) {
		const auto face_dim = f.get_dimension();
		auto const &this_aunt = aunts[f];
		if (!this_aunt.empty()) {
			std::array<integer, NDIM> lb, ub;
			lb[XDIM] = lb[YDIM] = lb[ZDIM] = RAD_BW;
			ub[XDIM] = ub[YDIM] = ub[ZDIM] = INX + RAD_BW;
			if (f.get_side() == geo::MINUS) {
				lb[face_dim] = RAD_BW;
			} else {
				lb[face_dim] = INX + RAD_BW;
			}
			ub[face_dim] = lb[face_dim] + 1;
			auto data = rad_grid_ptr->get_flux_restrict(lb, ub, face_dim);
			this_aunt.send_rad_flux_correct(std::move(data), f.flip(), ci);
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
				futs[index++] = niece_rad_channels[f][quadrant].get_future().then(
						hpx::annotated_function([this, f, quadrant](hpx::future<std::vector<real> > &&fdata) -> void {
							const auto face_dim = f.get_dimension();
							std::array<integer, NDIM> lb, ub;
							switch (face_dim) {
							case XDIM:
								lb[XDIM] = (f.get_side() == geo::MINUS ? 0 : INX) + RAD_BW;
								lb[YDIM] = quadrant.get_side(0) * (INX / 2) + RAD_BW;
								lb[ZDIM] = quadrant.get_side(1) * (INX / 2) + RAD_BW;
								ub[XDIM] = lb[XDIM] + 1;
								ub[YDIM] = lb[YDIM] + (INX / 2);
								ub[ZDIM] = lb[ZDIM] + (INX / 2);
								break;
							case YDIM:
								lb[XDIM] = quadrant.get_side(0) * (INX / 2) + RAD_BW;
								lb[YDIM] = (f.get_side() == geo::MINUS ? 0 : INX) + RAD_BW;
								lb[ZDIM] = quadrant.get_side(1) * (INX / 2) + RAD_BW;
								ub[XDIM] = lb[XDIM] + (INX / 2);
								ub[YDIM] = lb[YDIM] + 1;
								ub[ZDIM] = lb[ZDIM] + (INX / 2);
								break;
							case ZDIM:
							default:
								lb[XDIM] = quadrant.get_side(0) * (INX / 2) + RAD_BW;
								lb[YDIM] = quadrant.get_side(1) * (INX / 2) + RAD_BW;
								lb[ZDIM] = (f.get_side() == geo::MINUS ? 0 : INX) + RAD_BW;
								ub[XDIM] = lb[XDIM] + (INX / 2);
								ub[YDIM] = lb[YDIM] + (INX / 2);
								ub[ZDIM] = lb[ZDIM] + 1;
								break;
							}
							rad_grid_ptr->set_flux_restrict(GET(fdata), lb, ub, face_dim);
						}, "node_server::exchange_rad_flux_corrections::set_flux_restrict"));
			}
		}
	}
	return hpx::when_all(std::move(futs)).then([](future<decltype(futs)> fout) {
		auto fin = GET(fout);
		for (auto &f : fin) {
			GET(f);
		}
	});
	}, "node_server::set_rad_flux_restrict")();
}

void rad_grid::set_flux_restrict(const std::vector<real> &data, const std::array<integer, NDIM> &lb,
		const std::array<integer, NDIM> &ub, const geo::dimension &dim) {

	integer index = 0;
	for (integer field = 0; field != NRF; ++field) {
		for (integer i = lb[XDIM]; i < ub[XDIM]; ++i) {
			for (integer j = lb[YDIM]; j < ub[YDIM]; ++j) {
				for (integer k = lb[ZDIM]; k < ub[ZDIM]; ++k) {
					const integer iii = octotiger::radiation::face_index(INX, dim, i - RAD_BW, j - RAD_BW, k - RAD_BW);
					flux[dim][field][iii] = data[index];
					++index;
				}
			}
		}
	}
}

std::vector<real> rad_grid::get_flux_restrict(const std::array<integer, NDIM> &lb, const std::array<integer, NDIM> &ub,
		const geo::dimension &dim) const {

	std::vector < real > data;
	integer size = 1;
	for (auto &dim : geo::dimension::full_set()) {
		size *= (ub[dim] - lb[dim]);
	}
	size /= (NCHILD / 2);
	size *= NRF;
	data.reserve(size);
	const integer stride1 = dim == XDIM ? INX : INX * (INX + 1);
	const integer stride2 = dim == ZDIM ? INX + 1 : 1;
	for (integer field = 0; field != NRF; ++field) {
		for (integer i = lb[XDIM]; i < ub[XDIM]; i += 2) {
			for (integer j = lb[YDIM]; j < ub[YDIM]; j += 2) {
				for (integer k = lb[ZDIM]; k < ub[ZDIM]; k += 2) {
					const integer i00 = octotiger::radiation::face_index(INX, dim, i - RAD_BW, j - RAD_BW, k - RAD_BW);
					const integer i10 = i00 + stride1;
					const integer i01 = i00 + stride2;
					const integer i11 = i00 + stride1 + stride2;
					real value = ZERO;
					value += flux[dim][field][i00];
					value += flux[dim][field][i10];
					value += flux[dim][field][i01];
					value += flux[dim][field][i11];
					value /= real(4);
					data.push_back(value);
				}
			}
		}
	}
	return data;
}

void node_server::all_rad_bounds(real time) {
//	if( my_location.level() == 0 ) printf( "\nbounds 1\n");
	GET(exchange_interlevel_rad_data());
//	if( my_location.level() == 0 ) printf( "\nbounds 2\n");
	collect_radiation_bounds(time);
//	if( my_location.level() == 0 ) printf( "\nbounds 3\n");
	send_rad_amr_bounds();
//	if( my_location.level() == 0 ) printf( "\nbounds 4\n");
	rcycle++;
}

hpx::future<void> node_server::exchange_interlevel_rad_data() {

	hpx::future<void> f = hpx::make_ready_future();
	integer ci = my_location.get_child_index();

	if (is_refined) {
		for (auto const &ci : geo::octant::full_set()) {
			auto data = GET(child_rad_channels[ci].get_future(rcycle));
			rad_grid_ptr->set_restrict(data, ci);
		}
	}
	if (my_location.level() > 0) {
		auto data = rad_grid_ptr->get_restrict();
		parent.send_rad_children(std::move(data), ci, rcycle);
	}
	return hpx::make_ready_future();
}

void node_server::collect_radiation_bounds(real time) {

	rad_grid_ptr->clear_amr();
	for (auto const &dir : geo::direction::full_set()) {
		if (!neighbors[dir].empty()) {
			auto bdata = rad_grid_ptr->get_boundary(dir);
			neighbors[dir].send_rad_boundary(std::move(bdata), dir.flip(), rcycle);
		}
	}

	// Parent packets overlap by one stencil cell. Complete the writes to
	// each block in order so interpolation always sees one coherent state.
	if (my_location.level() != 0) {
		for (auto const &dir : geo::direction::full_set()) {
			auto packet = sibling_rad_channels[dir].get_future(rcycle).get();
			if (neighbors[dir].empty()) {
				rad_grid_ptr->set_rad_amr_boundary(packet.data, dir);
			} else {
				rad_grid_ptr->set_boundary(packet.data, dir);
			}
		}
	}
	rad_grid_ptr->complete_rad_amr_boundary();
	for (auto &face : geo::face::full_set()) {
		if (my_location.is_physical_boundary(face)) {
			rad_grid_ptr->set_physical_boundaries(face, time);
		}
	}

}

void rad_grid::initialize_erad(const std::vector<safe_real>& rho, const std::vector<safe_real>& tau) {
	const real fgamma = grid::get_fgamma();
	for (integer xi = RAD_BW; xi != RAD_NX - RAD_BW; ++xi) {
		for (integer yi = RAD_BW; yi != RAD_NX - RAD_BW; ++yi) {
			for (integer zi = RAD_BW; zi != RAD_NX - RAD_BW; ++zi) {
				const auto D = H_BW - RAD_BW;
				const integer iiir = rindex(xi, yi, zi);
				const integer iiih = hindex(xi + D, yi + D, zi + D);
				const real ei = POWER(tau[iiih], fgamma);
				U[er_i][iiir] = B_p(double(rho[iiih]), double(ei), double(mmw[iiir])) * (4.0 * M_PI / physcon().c);
				U[fx_i][iiir] = U[fy_i][iiir] = U[fz_i][iiir] = 0.0;
			}
		}
	}
}

rad_grid::rad_grid(real _dx) : dx(_dx) {
	allocate();
}

rad_grid::rad_grid() {
	allocate();
}

void rad_grid::set_boundary(const std::vector<real> &data, const geo::direction &dir) {

	std::array<integer, NDIM> lb, ub;
	const auto count = NRF * get_boundary_size(lb, ub, dir, OUTER, INX, RAD_BW);
	// A covered neighbor sends only moments. Fine-grid reflux replaces
	// the coarse flux on that face, so it needs no covered optical depth.
	const bool has_tau = exchange_tau && data.size() > count;
	assert(!has_tau || (dir.is_face() && data.size() == count + INX * INX));
	integer iter = 0;

	for (integer field = 0; field != NRF + has_tau; ++field) {
		if (field == NRF) {
			get_boundary_size(lb, ub, dir, OUTER, INX, RAD_BW, 1);
		}
		auto *Ufield = field == NRF ? cell_tau.get() : U[field].data();
		for (integer i = lb[XDIM]; i < ub[XDIM]; ++i) {
			for (integer j = lb[YDIM]; j < ub[YDIM]; ++j) {
				for (integer k = lb[ZDIM]; k < ub[ZDIM]; ++k) {
					Ufield[rindex(i, j, k)] = data[iter];
					++iter;
				}
			}
		}
	}
	assert(iter == data.size());
}

std::vector<real> rad_grid::get_boundary(const geo::direction &dir) {

	std::array<integer, NDIM> lb, ub;
	std::vector < real > data;
	integer size = NRF * get_boundary_size(lb, ub, dir, INNER, INX, RAD_BW);
	const bool send_tau = exchange_tau && !is_covered && dir.is_face();
	data.resize(size + (send_tau ? INX * INX : 0));
	integer iter = 0;

	for (integer field = 0; field != NRF + send_tau; ++field) {
		if (field == NRF) {
			get_boundary_size(lb, ub, dir, INNER, INX, RAD_BW, 1);
		}
		const auto *Ufield = field == NRF ? cell_tau.get() : U[field].data();
		for (integer i = lb[XDIM]; i < ub[XDIM]; ++i) {
			for (integer j = lb[YDIM]; j < ub[YDIM]; ++j) {
				for (integer k = lb[ZDIM]; k < ub[ZDIM]; ++k) {
					data[iter] = Ufield[rindex(i, j, k)];
					++iter;
				}
			}
		}
	}

	assert(iter == data.size());
	return data;
}

void rad_grid::set_field(real v, integer f, integer i, integer j, integer k) {
	U[f][rindex(i, j, k)] = v;
}

real rad_grid::get_field(integer f, integer i, integer j, integer k) const {
	return U[f][rindex(i, j, k)];
}

// A newly refined block inherits piecewise constant parent moments.
// Send each coarse cell once and fill its 2x2x2 octet on the child.
void rad_grid::set_prolong(const std::vector<real> &data) {
	assert(data.size() == NRF * G_N3 / NCHILD);
	integer index = 0;
	for (int f = 0; f < NRF; ++f) {
		for (int i = RAD_BW; i < RAD_BW + INX; i += 2) {
			for (int j = RAD_BW; j < RAD_BW + INX; j += 2) {
				for (int k = RAD_BW; k < RAD_BW + INX; k += 2) {
					const auto base = rindex(i, j, k);
					const auto value = data[index++];
					for (auto offset : {integer(0), DY, DX, DX + DY}) {
						U[f][base + offset] = U[f][base + offset + 1] = value;
					}
				}
			}
		}
	}
}

std::vector<real> rad_grid::get_prolong(const std::array<integer, NDIM> &lb, const std::array<integer, NDIM> &ub) {
	auto lower = lb, upper = ub;
	for (int d = 0; d < NDIM; ++d) {
		assert(lb[d] % 2 == 0 && ub[d] - lb[d] == INX);
		lower[d] /= 2;
		upper[d] /= 2;
	}
	return get_subset(lower, upper);
}

std::vector<real> rad_grid::get_restrict() const {
	std::vector < real > data;
	data.reserve(NRF * G_N3 / NCHILD);
	for (integer f = 0; f != NRF; ++f) {
		for (integer i = RAD_BW; i < RAD_NX - RAD_BW; i += 2) {
			for (integer j = RAD_BW; j < RAD_NX - RAD_BW; j += 2) {
				for (integer k = RAD_BW; k < RAD_NX - RAD_BW; k += 2) {
					const integer iii = rindex(i, j, k);
					real v = ZERO;
					for (integer x = 0; x != 2; ++x) {
						for (integer y = 0; y != 2; ++y) {
							for (integer z = 0; z != 2; ++z) {
								const integer jjj = iii + x * RAD_NX * RAD_NX + y * RAD_NX + z;
								v += U[f][jjj];
							}
						}
					}
					v /= real(NCHILD);
					data.push_back(v);
				}
			}
		}
	}
	return data;
}

void rad_grid::set_restrict(const std::vector<real> &data, const geo::octant &octant) {
	assert(data.size() == NRF * G_N3 / NCHILD);
	integer index = 0;
	const integer i0 = octant.get_side(XDIM) * (INX / 2);
	const integer j0 = octant.get_side(YDIM) * (INX / 2);
	const integer k0 = octant.get_side(ZDIM) * (INX / 2);
	for (integer f = 0; f != NRF; ++f) {
		for (integer i = RAD_BW; i != RAD_NX / 2; ++i) {
			for (integer j = RAD_BW; j != RAD_NX / 2; ++j) {
				for (integer k = RAD_BW; k != RAD_NX / 2; ++k) {
					const integer iii = rindex(i + i0, j + j0, k + k0);
					U[f][iii] = data[index++];
				}
			}
		}
	}

}
;

void node_server::send_rad_amr_bounds() {
	if (is_refined) {
		constexpr auto full_set = geo::octant::full_set();
		for (auto &ci : full_set) {
			const auto &flags = amr_flags[ci];
			for (auto &dir : geo::direction::full_set()) {
				if (flags[dir]) {
					std::array<integer, NDIM> lb, ub;
					// Two fine ghost layers need one coarse layer, plus
					// a one-cell halo for the limited slope stencil.
					static_assert(RAD_BW == 2);
					constexpr integer half = INX / 2;
					get_boundary_size(lb, ub, dir, OUTER, half, RAD_BW, 1);
					for (integer dim = 0; dim != NDIM; ++dim) {
						const auto shift = ci.get_side(dim) * half;
						lb[dim] += shift - 1;
						ub[dim] += shift + 1;
					}
					auto data = rad_grid_ptr->get_subset(lb, ub);
					// A missing child neighbor with an existing parent neighbor
					// identifies a coarse leaf. Forward just its face quadrant.
					if (rad_grid_ptr->exchange_tau && dir.is_face() && !neighbors[dir].empty()) {
						get_boundary_size(lb, ub, dir, OUTER, half, RAD_BW, 1);
						const integer offset = rindex(ci[XDIM] * half, ci[YDIM] * half, ci[ZDIM] * half);
						for (integer i = lb[XDIM]; i < ub[XDIM]; ++i) {
							for (integer j = lb[YDIM]; j < ub[YDIM]; ++j) {
								for (integer k = lb[ZDIM]; k < ub[ZDIM]; ++k) {
									data.push_back(rad_grid_ptr->cell_tau[offset + rindex(i, j, k)]);
								}
							}
						}
					}
					children[ci].send_rad_amr_boundary(std::move(data), dir, rcycle);
				}
			}
		}
	}
}

using erad_init_action_type = node_server::erad_init_action;
HPX_REGISTER_ACTION(erad_init_action_type);

hpx::future<void> node_client::erad_init() const {
	return hpx::async<typename node_server::erad_init_action>(get_unmanaged_gid());
}

void node_server::erad_init() {
	std::array<hpx::future<void>, NCHILD> futs;
	int index = 0;
	if (is_refined) {
		for (auto &child : children) {
			futs[index++] = child.erad_init();
		}
	}
	if (opts().problem == DWD && opts().eos == WD && opts().restart_filename.empty()) {
		scf_options::initialize_wd_heat(*grid_ptr);
	}
	grid_ptr->rad_init();
	if (is_refined) {
		for (auto& child : futs) {
			child.get();
		}
	}
}

void rad_grid::set_rad_amr_boundary(const std::vector<real> &data, const geo::direction &dir) {
	PROFILE();

	ensure_shadow_grid();
	std::array<integer, NDIM> lb, ub;
	int l = 0;
	get_boundary_size(lb, ub, dir, OUTER, INX / 2, RAD_BW, 1);
	for (int i = lb[0]; i < ub[0]; i++) {
		for (int j = lb[1]; j < ub[1]; j++) {
			for (int k = lb[2]; k < ub[2]; k++) {
				is_coarse.set(rSindex(i, j, k));
				assert(i < RAD_BW || i >= RS_NX - RAD_BW || j < RAD_BW || j >= RS_NX - RAD_BW || k < RAD_BW || k >= RS_NX - RAD_BW);
			}
		}
	}

	for (int dim = 0; dim < NDIM; dim++) {
		--lb[dim];
		++ub[dim];
	}

	for (int f = 0; f < NRF; f++) {
		for (int i = lb[0]; i < ub[0]; i++) {
			for (int j = lb[1]; j < ub[1]; j++) {
				for (int k = lb[2]; k < ub[2]; k++) {
					Ushad[f][rSindex(i, j, k)] = data[l++];
				}
			}
		}
	}
	if (exchange_tau && l < data.size()) {
		assert(dir.is_face() && data.size() == l + (INX / 2) * (INX / 2));
		get_boundary_size(lb, ub, dir, OUTER, INX, RAD_BW, 1);
		const auto dim = dir.to_face().get_dimension();
		const auto stride1 = dim == XDIM ? DY : DX;
		const auto stride2 = dim == ZDIM ? DY : DZ;
		const auto start = rindex(lb[XDIM], lb[YDIM], lb[ZDIM]);
		// Each coarse extinction covers a 2x2 patch. Optical depth
		// scales with the local cell width, which halves on refinement.
		for (integer i = 0; i < INX; i += 2) {
			for (integer j = 0; j < INX; j += 2) {
				const auto q = start + i * stride1 + j * stride2;
				const auto tau = 0.5 * data[l++];
				cell_tau[q] = cell_tau[q + stride1] = tau;
				cell_tau[q + stride2] = cell_tau[q + stride1 + stride2] = tau;
			}
		}
	}
	assert(l == data.size());
}

void rad_grid::complete_rad_amr_boundary() {
	PROFILE();
	if (is_coarse.none()) {
		return;
	}
	const auto c = physcon().c / opts().clight_retard;
	for (int i0 = 1; i0 < RS_NX - 1; ++i0) {
		for (int j0 = 1; j0 < RS_NX - 1; ++j0) {
			for (int k0 = 1; k0 < RS_NX - 1; ++k0) {
				const int center = rSindex(i0, j0, k0);
				if (!is_coarse[center]) {
					continue;
				}

				// Opposite children have opposite slopes. Reuse the 13 independent
				// stencil directions and keep only this octet until it is limited.
				std::array<std::array<real, NCHILD>, NRF> child;
				for (int f = 0; f < NRF; ++f) {
#ifndef NDEBUG
					child[f].fill(std::numeric_limits<real>::signaling_NaN());
#endif
					auto const &u = Ushad[f];
					const auto u0 = u[center];
					const auto slope = [&](int offset) {
						return minmod_theta(u[center + offset] - u0, u0 - u[center - offset], 64. / 37.);
					};
					const auto sx = slope(RS_DNX);
					const auto sy = slope(RS_DNY);
					const auto sz = slope(RS_DNZ);
					const auto yz_plus = slope(RS_DNY + RS_DNZ);
					const auto yz_minus = slope(RS_DNY - RS_DNZ);
					const auto xz_plus = slope(RS_DNX + RS_DNZ);
					const auto xz_minus = slope(RS_DNX - RS_DNZ);
					for (int y : {-1, 1}) {
						const auto xy = slope(RS_DNX + y * RS_DNY);
						for (int z : {-1, 1}) {
							const auto yz = y * (y == z ? yz_plus : yz_minus);
							const auto xz = z > 0 ? xz_plus : xz_minus;
							const auto xyz = slope(RS_DNX + y * RS_DNY + z * RS_DNZ);
							const auto a = (9. / 64.) * (sx + y * sy + z * sz);
							const auto b = (3. / 64.) * (xy + yz + xz);
							const auto h = (1. / 64.) * xyz;
							const int q = 4 + 2 * (y > 0) + (z > 0);
							child[f][q] = ((u0 + a) + b) + h;
							child[f][7 - q] = ((u0 - a) - b) - h;
						}
					}
				}

				// cE - |F| is concave. A common slope factor based on the worst
				// deficit preserves the coarse mean and keeps all eight states
				// realizable. Leave admissible octets unchanged.
				const auto ce0 = c * Ushad[er_i][center];
				const auto guard = 16 * std::numeric_limits<real>::epsilon() * ce0;
				const auto norm2 = [](real x, real y, real z) { return x * x + y * y + z * z; };
				real deficit = 0.;
				for (int q = 0; q < NCHILD; ++q) {
					const auto ce = c * child[er_i][q];
					const auto f2 = norm2(child[fx_i][q], child[fy_i][q], child[fz_i][q]);
					if (ce <= 0. || f2 > ce * ce) {
						deficit = std::max(deficit, std::sqrt(f2) - ce + guard);
					}
				}
				if (deficit > 0.) {
					const auto f0 = std::sqrt(norm2(Ushad[fx_i][center], Ushad[fy_i][center], Ushad[fz_i][center]));
					const auto margin = std::max(ce0 - f0 - guard, 0.);
					const auto theta = margin / (margin + deficit);
					for (int f = 0; f < NRF; ++f) {
						const auto u0 = Ushad[f][center];
						for (auto &v : child[f]) {
							v = u0 + theta * (v - u0);
						}
					}
				}

				// Each coarse ghost center supplies a complete fine octet.
				for (int q = 0; q < NCHILD; ++q) {
					const int i = 2 * i0 - RAD_BW + (q >> 2);
					const int j = 2 * j0 - RAD_BW + ((q >> 1) & 1);
					const int k = 2 * k0 - RAD_BW + (q & 1);
					const int index = rindex(i, j, k);
					for (int f = 0; f < NRF; ++f) {
						U[f][index] = child[f][q];
					}
				}
			}
		}
	}
}

std::vector<real> rad_grid::get_subset(const std::array<integer, NDIM> &lb, const std::array<integer, NDIM> &ub) {
	PROFILE();
	std::vector<real> data;
	const auto count = NRF * (ub[0] - lb[0]) * (ub[1] - lb[1]) * (ub[2] - lb[2]);
	data.reserve(count + (exchange_tau ? INX * INX / 4 : 0));
	for (int f = 0; f < NRF; ++f) {
		for (int i = lb[0]; i < ub[0]; ++i) {
			for (int j = lb[1]; j < ub[1]; ++j) {
				const auto row = U[f].data() + rindex(i, j, lb[2]);
				data.insert(data.end(), row, row + (ub[2] - lb[2]));
			}
		}
	}
	return data;
}

using send_rad_amr_boundary_action_type = node_server:: send_rad_amr_boundary_action;
HPX_REGISTER_ACTION(send_rad_amr_boundary_action_type);

void node_server::recv_rad_amr_boundary(std::vector<real> &&bdata, const geo::direction &dir, std::size_t cycle) {
	sibling_rad_type tmp;
	tmp.data = std::move(bdata);
	tmp.direction = dir;
	sibling_rad_channels[dir].set_value(std::move(tmp), cycle);
}

void node_client::send_rad_amr_boundary(std::vector<real> &&data, const geo::direction &dir, std::size_t cycle) const {
	hpx::apply<typename node_server::send_rad_amr_boundary_action>(get_unmanaged_gid(), std::move(data), dir, cycle);
}

#endif

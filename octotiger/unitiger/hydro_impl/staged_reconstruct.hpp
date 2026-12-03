// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#pragma once

#include "octotiger/unitiger/hydro.hpp"
#include "octotiger/unitiger/physics_impl.hpp"

namespace hydro {

// The three-dimensional legacy kernel uses specific momenta and internal
// energy during reconstruction. The contact sensor uses conserved variables.
template<int INX, class Read, class Field>
void prepare_reconstruction_cell(const Read& read, const x_type& X, safe_real omega,
		int cell, const Field& value, safe_real* pressure) {
	using p = physics<3>;
	using geometry = cell_geometry<3, INX>;
	if (pressure) *pressure = p::contact_pressure(read, cell);
	const auto rho = read(p::rho_i, cell);
	const auto inverse = 1.0 / rho;
	value(p::rho_i) = rho;
	value(p::tau_i) = read(p::tau_i, cell);
	auto internal = read(p::egas_i, cell);
	for (int dim = 0; dim < 3; ++dim) {
		const auto momentum = read(p::sx_i + dim, cell);
		internal -= 0.5 * momentum * momentum * inverse;
		value(p::sx_i + dim) = momentum * inverse;
	}
	value(p::egas_i) = internal;
	for (int si = 0; si < p::get_n_species(); ++si) {
		value(p::spc_i + si) = read(p::spc_i + si, cell) * inverse;
	}
	value(p::pot_i) = read(p::pot_i, cell) * inverse;
	constexpr auto levi = geometry::levi_civita();
	for (int n = 0; n < 3; ++n) {
		auto angular = read(p::lx_i + n, cell) * inverse;
		for (int m = 0; m < 3; ++m) {
			for (int q = 0; q < 3; ++q) {
				if (const auto sign = levi[n][m][q]) {
					angular -= sign * X[m][cell] * value(p::sx_i + q);
				}
			}
		}
		value(p::lx_i + n) = angular;
	}
	value(p::sx_i) += omega * X[1][cell];
	value(p::sy_i) -= omega * X[0][cell];
}

// Restore one complete quadrature state to conserved inertial variables.
template<int INX, class Field>
void finish_reconstructed_state(const Field& value, const x_type& X, safe_real omega,
		safe_real dx, int cell, int d) {
	using p = physics<3>;
	using geometry = cell_geometry<3, INX>;
	constexpr auto locations = geometry::xloc();
	std::array<safe_real, 3> x;
	for (int dim = 0; dim < 3; ++dim) {
		x[dim] = X[dim][cell] + 0.5 * locations[d][dim] * dx;
	}
	value(p::sx_i) -= omega * x[1];
	value(p::sy_i) += omega * x[0];
	const auto rho = value(p::rho_i);
	constexpr auto levi = geometry::levi_civita();
	for (int n = 0; n < 3; ++n) {
		auto& angular = value(p::lx_i + n);
		// Match the summation order in physics::post_recon.
		for (int q = 0; q < 3; ++q) {
			for (int m = 0; m < 3; ++m) {
				if (const auto sign = levi[n][m][q]) {
					angular += sign * x[m] * value(p::sx_i + q);
				}
			}
		}
		angular *= rho;
	}
	for (int dim = 0; dim < 3; ++dim) {
		auto& velocity = value(p::sx_i + dim);
		value(p::egas_i) += 0.5 * velocity * velocity * rho;
		velocity *= rho;
	}
	value(p::pot_i) *= rho;
	safe_real sum = 0;
	for (int si = 0; si < p::get_n_species(); ++si) {
		auto& species = value(p::spc_i + si);
		sum += species;
		species *= rho;
	}
	if (sum <= 0) {
		printf("NO SPECIES %i\n", cell);
		abort();
	}
	const auto inverse = 1.0 / sum;
	for (int si = 0; si < p::get_n_species(); ++si) value(p::spc_i + si) *= inverse;
}

template<int INX, class RowAt, class Pressure, class Forward, class Reverse>
void reconstruct_cell_pair(const hydro_computer<3, INX, physics<3>>& hydro, int cell, int d,
		const RowAt& row_at, const Pressure& pressure, const x_type& X, safe_real omega,
		safe_real dx, const Forward& forward, const Reverse& reverse, unsigned output_mask = ~0u) {
	using geometry = cell_geometry<3, INX>;
	const auto offset = geometry::direction()[d];
	const auto* left2 = row_at(cell - 2 * offset);
	const auto* left1 = row_at(cell - offset);
	const auto* center = row_at(cell);
	const auto* right1 = row_at(cell + offset);
	const auto* right2 = row_at(cell + 2 * offset);
	const auto& detect = hydro.get_disc_detect();
	const auto& smooth = hydro.get_smooth_field();
	safe_real jump = 0.0;
	bool have_jump = false;
	for (int f = 0; f < hydro.get_nf(); ++f) {
		const auto umm = left2[f];
		const auto um = left1[f];
		const auto u0 = center[f];
		const auto up = right1[f];
		const auto upp = right2[f];
		const auto lm = u0 - um;
		const auto lp = up - u0;
		const auto s0 = minmod_theta(lp, lm, 2.0);
		const auto sm = minmod_theta(lm, um - umm, 2.0);
		const auto sp = minmod_theta(upp - up, lp, 2.0);
		auto qp = 0.5 * (u0 + up) + (1.0 / 6.0) * (s0 - sp);
		auto qm = 0.5 * (um + u0) + (1.0 / 6.0) * (sm - s0);
		if (detect[f]) {
			if (!have_jump) {
				const auto pr = pressure(cell + offset);
				const auto pl = pressure(cell - offset);
				jump = (std::abs(pr - pl) / std::min(std::abs(pr), std::abs(pl))) /
					(physics<3>::fgamma_ * 0.1);
				have_jump = true;
			}
			steepen_ppm_contact(umm, um, u0, up, upp, jump, qp, qm);
		}
		if (!smooth[f]) make_monotone(qp, u0, qm);
		forward(f) = qp;
		reverse(f) = qm;
	}
	// Both PPM endpoints participate in limiting. Only the traces consumed
	// by a flux need converting to conserved quantities at their quadrature point.
	if (output_mask & (1u << d)) finish_reconstructed_state<INX>(forward, X, omega, dx, cell, d);
	const int flipped = geometry::NDIR - 1 - d;
	if (output_mask & (1u << flipped)) finish_reconstructed_state<INX>(reverse, X, omega, dx, cell, flipped);
}

} // namespace hydro

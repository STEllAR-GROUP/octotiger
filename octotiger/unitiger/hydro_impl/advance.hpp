//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
#pragma once

#include "octotiger/unitiger/physics.hpp"
#include "octotiger/unitiger/physics_impl.hpp"

template<int NDIM, int INX, class PHYS>
template<class Flux>
void hydro_computer<NDIM, INX, PHYS>::advance(hydro::state_type &saved, hydro::state_type &U, const Flux &F, const hydro::x_type &X,
		safe_real dx, safe_real dt, unitiger_time::stage_coefficients stage, safe_real omega) {
	static thread_local hydro::state_type dudt;
	if (dudt.size() != std::size_t(nf_)) {
		dudt.resize(nf_);
		for (auto& field : dudt) field.resize(geo::H_N3);
	}
	const auto &indices = this->get_indexes(geo::H_BW, geo::NDIR / 2);
	for (int f = 0; f < nf_; f++) {
		for (const auto &i : indices) {
			dudt[f][i] = 0.0;
		}
	}
	for (int dim = 0; dim < NDIM; dim++) {
		for (int f = 0; f < nf_; f++) {
			for (const auto &i : indices) {
				const auto fr = F[dim][f][i + geo::H_DN[dim]];
				const auto fl = F[dim][f][i];
				dudt[f][i] -= (fr - fl) * INVERSE(dx);
			}
		}
	}
	PHYS ::template source<INX>(dudt, U, F, X, omega, dx);
	const double stage_dt = dt * stage.step_fraction;
	if (stage.beta == 1.0) {
		for (int f = 0; f < nf_; ++f) {
			for (const auto i : indices) U[f][i] += dudt[f][i] * stage_dt;
		}
		return;
	}
	for (int f = 0; f < nf_; f++) {
		for (const auto &i : indices) {
			const double euler = U[f][i] + dudt[f][i] * stage_dt;
			U[f][i] = stage.update(saved[f][i], euler);
		}
	}

}


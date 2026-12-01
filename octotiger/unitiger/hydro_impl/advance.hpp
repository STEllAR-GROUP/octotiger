//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
#pragma once

#include "octotiger/unitiger/physics.hpp"
#include "octotiger/unitiger/physics_impl.hpp"

template<int NDIM, int INX, class PHYS>
template<class Flux>
void hydro_computer<NDIM, INX, PHYS>::advance(const hydro::state_type &U0, hydro::state_type &U, const Flux &F, const hydro::x_type &X,
		safe_real dx, safe_real dt, safe_real beta, safe_real omega) {
	static thread_local std::vector<std::vector<safe_real>> dudt(nf_, std::vector < safe_real > (geo::H_N3));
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
	if (beta == 1.0) {
		for (int f = 0; f < nf_; ++f) {
			for (const auto i : indices) U[f][i] += dudt[f][i] * dt;
		}
		return;
	}
	for (int f = 0; f < nf_; f++) {
		for (const auto &i : indices) {
			safe_real u0 = U0[f][i];
			safe_real u1 = U[f][i] + dudt[f][i] * dt;
			U[f][i] = u0 * (1.0 - beta) + u1 * beta;
		}
	}

}


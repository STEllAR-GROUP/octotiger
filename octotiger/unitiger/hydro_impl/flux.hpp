//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#ifndef OCTOTIGER____FLUX____HPP123
#define OCTOTIGER____FLUX____HPP123

#include <algorithm>
#include <type_traits>

#include "octotiger/unitiger/hydro_impl/helmholtz_flux_slab.hpp"
#include "octotiger/unitiger/physics.hpp"
#include "octotiger/unitiger/physics_impl.hpp"
#include "octotiger/common_kernel/struct_of_array_data.hpp"

//#define FACE_ONLY_HYDRO

template<int NDIM, int INX, class PHYS>
timestep_t hydro_computer<NDIM, INX, PHYS>::flux(const hydro::state_type &U, const hydro::recon_type<NDIM> &Q, hydro::flux_type &F, hydro::x_type &X,	safe_real omega) {

	PROFILE();
	// input Q, X
	// output F

	timestep_t ts;
	ts.a = 0.0;
	// bunch of tmp containers
	static thread_local std::vector<safe_real> UR(nf_), UL(nf_), this_flux(nf_);

    // bunch of small helpers
	static const cell_geometry<NDIM, INX> geo;
	static constexpr auto faces = geo.face_pts();
	static constexpr auto weights = geo.face_weight();
	static constexpr auto xloc = geo.xloc();
	static constexpr auto levi_civita = geo.levi_civita();

	const auto dx = X[0][geo.H_DNX] - X[0][0];
	int max_index = 0;
	auto processFaces = [&](int dim, auto firstFace, auto lastFace, auto const &fluxSide) {

		std::array<int, geo.NFACEDIR> leftDirections;
		for (int fi = 0; fi < geo.NFACEDIR; ++fi) {
			leftDirections[fi] = geo.flip_dim(faces[dim][fi], dim);
		}
		for (auto face = firstFace; face != lastFace; ++face) {
			int const i = *face;
			for (int f = 0; f < nf_; ++f) {
				F[dim][f][i] = 0.0;
			}
			safe_real ap = 0.0, am = 0.0;
			safe_real this_ap, this_am;
			for (int fi = 0; fi < geo.NFACEDIR; fi++) {
#ifdef FACE_ONLY_HYDRO
				if( fi != 0 ) {
					continue;
				}
#endif
				const auto d = faces[dim][fi];
				// why store this?
				for (int f = 0; f < nf_; f++) { 
					UR[f] = Q[f][d][i];
					UL[f] = Q[f][leftDirections[fi]][i - geo.H_DN[dim]];
				}
				std::array < safe_real, NDIM > x;
				std::array < safe_real, NDIM > vg;
				for (int dim = 0; dim < NDIM; dim++) {
					x[dim] = X[dim][i] + 0.5 * xloc[d][dim] * dx;
				}
				if HOST_CONSTEXPR (NDIM > 1) {
					vg[0] = -omega * (X[1][i] + 0.5 * xloc[d][1] * dx);
					vg[1] = +omega * (X[0][i] + 0.5 * xloc[d][0] * dx);
					if HOST_CONSTEXPR (NDIM == 3) {
						vg[2] = 0.0;
					}
				} else {
					vg[0] = 0.0;
				}

				safe_real amr, apr, aml, apl;
				static thread_local std::vector<safe_real> FR(nf_), FL(nf_);

				fluxSide(UR, FR, amr, apr, x, vg, dim, i, d);
				fluxSide(UL, FL, aml, apl, x, vg, dim, i - geo.H_DN[dim], leftDirections[fi]);
				this_ap = std::max(std::max(apr, apl), safe_real(0.0));
				this_am = std::min(std::min(amr, aml), safe_real(0.0));
#pragma ivdep
				for (int f = 0; f < nf_; f++) {
					// this isn't vectorized
					if (this_ap - this_am != 0.0) { 
						this_flux[f] = (this_ap * FL[f] - this_am * FR[f] + this_ap * this_am * (UR[f] - UL[f])) / (this_ap - this_am);
						//const auto a = std::max(this_ap, -this_am);
				//		this_flux[f] = 0.5 * (FL[f] + FR[f] - a * (UR[f] - UL[f]));
					} else {
						this_flux[f] = (FL[f] + FR[f]) / 2.0;
					}
				}
				am = std::min(am, this_am);
				ap = std::max(ap, this_ap);
#pragma ivdep
				for (int f = 0; f < nf_; f++) {
#ifdef FACE_ONLY_HYDRO
					F[dim][f][i] += this_flux[f];
#else
					F[dim][f][i] += weights[fi] * this_flux[f];
#endif
				}
			}
			const auto this_amax = std::max(ap, safe_real(-am));
			// Preserve dimension-major visitation order when wave speeds tie.
			if (this_amax > ts.a || (this_amax == ts.a && ts.a > 0.0 &&
			    (dim < ts.dim || (dim == ts.dim && i < max_index)))) {
				ts.a = this_amax;
				ts.x = X[0][i];
				ts.y = X[1][i];
				ts.z = X[2][i];
				ts.ur = UL;
				ts.ul = UR;
				ts.dim = dim;
				max_index = i;
			}
		}
	};

#ifndef FACE_ONLY_HYDRO
	if constexpr (NDIM == 3 && std::is_same_v<PHYS, physics<3>>) {
		if (PHYS::usesHelmholtz()) {
			HelmholtzFluxSlab<INX> slab;
			auto cachedFlux = [&](auto const &state, auto &flux, auto &minus, auto &plus,
			        auto const &position, auto const &velocityGrid, int dim, int cell, int dir) {
				auto const &[pressure, soundSpeed] = slab.get(cell, dir);
				auto const velocity = state[PHYS::sx_i + dim] / state[PHYS::rho_i];
				PHYS::template physicalFluxFromPrimitive<INX>(state, flux, dim, minus, plus,
				    position, velocityGrid, pressure, velocity, soundSpeed);
			};
			for (int x = geo.H_BW - 1; x <= geo.H_BW + INX; ++x) {
				slab.template fill<PHYS>(x, Q);
				if (x == geo.H_BW - 1) {
					continue;
				}
				for (int dim = 0; dim < NDIM; ++dim) {
					auto const &indices = geo.get_indexes(3, faces[dim][0]);
					auto const first = std::lower_bound(indices.begin(), indices.end(), x * geo.H_DNX);
					auto const last = std::lower_bound(first, indices.end(), (x + 1) * geo.H_DNX);
					processFaces(dim, first, last, cachedFlux);
				}
			}
			return ts;
		}
	}
#endif
	auto physicalFlux = [](auto const &state, auto &flux, auto &minus, auto &plus,
	        auto &position, auto &velocityGrid, int dim, int, int) {
		PHYS::template physical_flux<INX>(state, flux, dim, minus, plus, position, velocityGrid);
	};
	for (int dim = 0; dim < NDIM; ++dim) {
		auto const &indices = geo.get_indexes(3, faces[dim][0]);
		processFaces(dim, indices.begin(), indices.end(), physicalFlux);
	}

	return ts;
}
#endif

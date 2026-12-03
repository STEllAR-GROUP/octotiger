//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#ifndef OCTOTIGER____FLUX____HPP123
#define OCTOTIGER____FLUX____HPP123

#include <type_traits>

#include "octotiger/unitiger/physics.hpp"
#include "octotiger/unitiger/physics_impl.hpp"
#include "octotiger/common_kernel/struct_of_array_data.hpp"

//#define FACE_ONLY_HYDRO

// The whole-block and staged walks use the identical quadrature and wave-speed reduction.
template<int NDIM, int INX, class PHYS, class Right, class Left, class Output>
void integrate_hydro_face(int nf, int dim, int i, const hydro::x_type& X, safe_real omega,
        safe_real dx, Right right, Left left, Output out, timestep_t& ts, int& best_key) {
    using geo = cell_geometry<NDIM, INX>;
    static constexpr auto faces = geo::face_pts();
    static constexpr auto weights = geo::face_weight();
    static constexpr auto xloc = geo::xloc();
    static thread_local std::vector<safe_real> UR(nf), UL(nf), this_flux(nf);
    for (int f = 0; f < nf; ++f) out(f) = 0.0;
	safe_real ap = 0.0, am = 0.0;
	safe_real this_ap, this_am;
	for (int fi = 0; fi < geo::NFACEDIR; fi++) {
#ifdef FACE_ONLY_HYDRO
		if( fi != 0 ) {
			continue;
		}
#endif
		const auto d = faces[dim][fi];
		for (int f = 0; f < nf; f++) {
			UR[f] = right(fi, d, f);
			UL[f] = left(fi, geo::flip_dim(d, dim), f);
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
		static thread_local std::vector<safe_real> FR(nf), FL(nf);

		PHYS::template physical_flux<INX>(UR, FR, dim, amr, apr, x, vg);
		PHYS::template physical_flux<INX>(UL, FL, dim, aml, apl, x, vg);
		this_ap = std::max(std::max(apr, apl), safe_real(0.0));
		this_am = std::min(std::min(amr, aml), safe_real(0.0));
#pragma ivdep
		for (int f = 0; f < nf; f++) {
			if (this_ap - this_am != 0.0) {
				this_flux[f] = (this_ap * FL[f] - this_am * FR[f] + this_ap * this_am * (UR[f] - UL[f])) / (this_ap - this_am);
			} else {
				this_flux[f] = (FL[f] + FR[f]) / 2.0;
			}
		}
		if constexpr (std::is_base_of_v<physics<NDIM>, PHYS>) {
			auto const facePotential = 0.5 * (UL[PHYS::pot_i] / UL[PHYS::rho_i]
			    + UR[PHYS::pot_i] / UR[PHYS::rho_i]);
			safe_real massFlux = 0.0;
			for (int f = PHYS::spc_i; f < nf; ++f) {
				massFlux += this_flux[f];
			}
			this_flux[PHYS::pot_i] = facePotential * massFlux;
		}
		am = std::min(am, this_am);
		ap = std::max(ap, this_ap);
#pragma ivdep
		for (int f = 0; f < nf; f++) {
#ifdef FACE_ONLY_HYDRO
			out(f) += this_flux[f];
#else
			out(f) += weights[fi] * this_flux[f];
#endif
		}
	}
	const auto this_amax = std::max(ap, safe_real(-am));
	const int key = dim * geo::H_N3 + i;
	if (this_amax > ts.a || (this_amax == ts.a && this_amax > 0.0 && key < best_key)) {
		ts.a = this_amax;
		ts.x = X[0][i];
		ts.y = X[1][i];
		ts.z = X[2][i];
		ts.ur = UL;
		ts.ul = UR;
		ts.dim = dim;
		best_key = key;
	}
}

template<int NDIM, int INX, class PHYS>
timestep_t hydro_computer<NDIM, INX, PHYS>::flux(const hydro::state_type&, const hydro::recon_type<NDIM>& Q,
        hydro::flux_type& F, hydro::x_type& X, safe_real omega) {
    PROFILE();
    static const cell_geometry<NDIM, INX> geometry;
    const auto dx = X[0][geo::H_DNX] - X[0][0];
    timestep_t ts{};
    int best_key = 0;
    for (int dim = 0; dim < NDIM; ++dim) {
        for (const auto i : geometry.get_indexes(3, geo::face_pts()[dim][0])) {
            integrate_hydro_face<NDIM, INX, PHYS>(nf_, dim, i, X, omega, dx,
                [&](int, int d, int f) { return Q[f][d][i]; },
                [&](int, int d, int f) { return Q[f][d][i - geo::H_DN[dim]]; },
                [&](int f) -> safe_real& { return F[dim][f][i]; }, ts, best_key);
        }
    }
    return ts;
}
#endif

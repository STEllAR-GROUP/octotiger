//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#ifndef OCTOTIGER____FLUX____HPP123
#define OCTOTIGER____FLUX____HPP123

#include "octotiger/unitiger/physics.hpp"
#include "octotiger/unitiger/physics_impl.hpp"
#include "octotiger/common_kernel/struct_of_array_data.hpp"

//#define FACE_ONLY_HYDRO

namespace hydro {

// Integrate one Riemann flux at each quadrature point using the same geometry
// and timestep reduction for the production solver and the Unitiger experiment.
template<int NDIM, int INX, class Flux, class FaceSolver>
timestep_t integrate_face_fluxes(const recon_type<NDIM>& Q, Flux& F, const x_type& X,
        safe_real omega, int nf, FaceSolver select_face) {

	PROFILE();
	// input Q, X
	// output F

	timestep_t ts{};
	// bunch of tmp containers
	static thread_local std::vector<safe_real> UR(nf), UL(nf), this_flux(nf);

    // bunch of small helpers
	static const cell_geometry<NDIM, INX> geo;
	static constexpr auto faces = geo.face_pts();
	static constexpr auto weights = geo.face_weight();
	static constexpr auto xloc = geo.xloc();

	const auto dx = X[0][geo.H_DNX] - X[0][0];

	for (int dim = 0; dim < NDIM; dim++) {

		const auto &indices = geo.get_indexes(geo.H_BW, faces[dim][0]);

		// zero-initialize F
		for (int f = 0; f < nf; f++) {
#pragma ivdep
			for (const auto &i : indices) {
				F[dim][f][i] = 0.0;
			}
		}

		for (const auto &i : indices) {
            auto solve = select_face(i, dim);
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
				for (int f = 0; f < nf; f++) {
					UR[f] = Q[f][d][i];
					UL[f] = Q[f][geo.flip_dim(d, dim)][i - geo.H_DN[dim]];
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

				solve(UL, UR, dim, x, vg, this_flux, this_am, this_ap);
				am = std::min(am, this_am);
				ap = std::max(ap, this_ap);
#pragma ivdep
				for (int f = 0; f < nf; f++) {
#ifdef FACE_ONLY_HYDRO
					F[dim][f][i] += this_flux[f];
#else
					F[dim][f][i] += weights[fi] * this_flux[f];
#endif
				}
			}
			const auto this_amax = std::max(ap, safe_real(-am));
			if (this_amax > ts.a) {
				ts.a = this_amax;
				ts.x = X[0][i];
				ts.y = NDIM >= 2 ? X[1][i] : 0.0;
				ts.z = NDIM >= 3 ? X[2][i] : 0.0;
				ts.ur = UL;
				ts.ul = UR;
				ts.dim = dim;
			}
		}
	}

	return ts;
}

// The two reconstructions supply different point sets to the same two-wave solver.
template<int INX, class PHYS, class Point, class Output>
inline void legacy_face_flux(const std::vector<safe_real>& UL, const std::vector<safe_real>& UR,
        int dim, Point& x, Point& vg, Output& flux, safe_real& am, safe_real& ap) {
    static thread_local std::vector<safe_real> FR(UL.size()), FL(UL.size());
    safe_real amr, apr, aml, apl;
    PHYS::template physical_flux<INX>(UR, FR, dim, amr, apr, x, vg);
    PHYS::template physical_flux<INX>(UL, FL, dim, aml, apl, x, vg);
    ap = std::max(std::max(apr, apl), safe_real(0.0));
    am = std::min(std::min(amr, aml), safe_real(0.0));
#pragma ivdep
    for (int f = 0; f < static_cast<int>(UL.size()); ++f) {
        flux[f] = ap != am
            ? (ap * FL[f] - am * FR[f] + ap * am * (UR[f] - UL[f])) / (ap - am)
            : (FL[f] + FR[f]) / 2.0;
    }
}

} // namespace hydro

template<int NDIM, int INX, class PHYS>
template<class Flux>
timestep_t hydro_computer<NDIM, INX, PHYS>::flux(const hydro::state_type&,
        const hydro::recon_type<NDIM>& Q, Flux& F, hydro::x_type& X, safe_real omega) {
    auto legacy = [](auto&... args) { hydro::legacy_face_flux<INX, PHYS>(args...); };
    return hydro::integrate_face_fluxes<NDIM, INX>(Q, F, X, omega, nf_, [legacy](int, int) { return legacy; });
}
#endif

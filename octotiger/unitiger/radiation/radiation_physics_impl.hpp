/*
 * physics_impl.hpp
 *
 *  Created on: Sep 30, 2019
 *      Author: dmarce1
 */

//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
#ifndef OCTOTIGER_UNITIGER_radiation_physics_HPP12443_
#define OCTOTIGER_UNITIGER_radiation_physics_HPP12443_

#include <algorithm>

#include "octotiger/unitiger/safe_real.hpp"
#include "octotiger/test_problems/blast.hpp"
#include "octotiger/test_problems/exact_sod.hpp"

template<int NDIM>
int radiation_physics<NDIM>::field_count() {
	return nf_;
}

template<int NDIM>
template<int INX>
void radiation_physics<NDIM>::physical_flux(std::vector<safe_real> &U, std::vector<safe_real> &F, int dim,
		safe_real &am, safe_real &ap, const std::array<safe_real, NDIM> &x, const std::array<safe_real, NDIM> &vg,
		safe_real c, safe_real reduced_c) {
	static const cell_geometry<NDIM, INX> geo;
	static constexpr auto levi_civita = geo.levi_civita();
	auto *fr = &U[fx_i];
	auto &er = U[er_i];
	if (er <= 0.0) {
		// The only realizable vacuum face has zero flux.
		er = 0.0;
		std::fill_n(fr, NDIM, 0.0);
	}
	const auto inv_cE = er > 0.0 ? 1.0 / (c * er) : 0.0;
	std::array<double, NDIM> f;
	double f2 = 0.0;
	for (int d = 0; d < NDIM; d++) {
		f[d] = fr[d] * inv_cE;
		f2 += f[d] * f[d];
	}
	// Componentwise PPM can reconstruct |F| > cE. Limit the face copy used
	// for both the physical flux and the HLL jump, preserving its direction.
	if (f2 > 1.0) {
		const auto scale = 1.0 / std::sqrt(f2);
		for (int d = 0; d < NDIM; d++) {
			f[d] *= scale;
			fr[d] *= scale;
		}
		f2 = 1.0;
	}

	// Levermore M1 closure and directional eigenvalues (Skinner & Ostriker
	// 2013, eq. 41a), expressed in f = F/(cE) to include isotropy directly.
	const auto s = std::sqrt(4.0 - 3.0 * f2);
	const auto isotropic = (s - 1.0) / 3.0;
	const auto directed = 3.0 * f[dim] / (2.0 + s);
	const auto width = std::sqrt(std::max(0.0, 2.0 * isotropic * (s - directed * f[dim])));
	const auto speed = reduced_c / s;
	ap = speed * (f[dim] + width) - vg[dim];
	am = speed * (f[dim] - width) - vg[dim];

	F[er_i] = (reduced_c / c) * fr[dim] - vg[dim] * er;
	const auto pressure_scale = c * reduced_c * er;
	for (int d = 0; d < NDIM; d++) {
		const auto eddington = directed * f[d] + (d == dim ? isotropic : 0.0);
		F[fx_i + d] = pressure_scale * eddington - vg[dim] * fr[d];
	}
	for (int n = 0; n < geo.NANGMOM; n++) {
		double angular_flux = 0.0;
		for (int m = 0; m < NDIM; m++) {
			angular_flux += levi_civita[n][m][dim] * x[m] * F[fx_i + m];
		}
		F[wx_i + n] = angular_flux;
	}

}

template<int NDIM>
template<int INX>
void radiation_physics<NDIM>::post_process(hydro::state_type &U, safe_real dx) {
	static const cell_geometry<NDIM, INX> geo;
}

template<int NDIM>
template<int INX>
void radiation_physics<NDIM>::source(hydro::state_type &dudt, const hydro::state_type &U, const hydro::flux_type &F,
		const hydro::x_type X, safe_real omega, safe_real dx) {
	static const cell_geometry<NDIM, INX> geo;

}

/*** Reconstruct uses this - GPUize****/

template<int NDIM>
template<int INX>
hydro::state_type const &radiation_physics<NDIM>::pre_recon(hydro::state_type const &U, hydro::x_type const X,
		safe_real omega) {
	static const cell_geometry<NDIM, INX> geo;
	static const auto indices = geo.find_indices(0, geo.H_NX);
	static thread_local hydro::state_type V;
	V = U;
	const auto dx = X[0][geo.H_DNX] - X[0][0];
	for (int j = 0; j < geo.H_NX_X; j++) {
		for (int k = 0; k < geo.H_NX_Y; k++) {
			for (int l = 0; l < geo.H_NX_Z; l++) {
				const int i = geo.to_index(j, k, l);
				const auto er = V[er_i][i];
				const auto erinv = er > 0.0 ? 1.0 / er : 0.0;
				for (int dim = 0; dim < NDIM; dim++) {
					V[fx_i + dim][i] *= erinv;
				}
				static constexpr auto lc = geo.levi_civita();
				for (int n = 0; n < geo.NANGMOM; n++) {
					V[wx_i + n][i] *= erinv;
					for (int m = 0; m < NDIM; m++) {
						for (int l = 0; l < NDIM; l++) {
							V[wx_i + n][i] -= lc[n][m][l] * X[m][i] * V[fx_i + l][i];
						}
					}
				}
			}
		}
	}
	return V;
}

/*** Reconstruct uses this - GPUize****/

template<int NDIM>
template<int INX>
void radiation_physics<NDIM>::post_recon(std::vector<std::vector<std::vector<safe_real>>> &Q, hydro::x_type const X,
		safe_real omega) {
	static const cell_geometry<NDIM, INX> geo;
	const auto dx = X[0][geo.H_DNX] - X[0][0];
	const auto xloc = geo.xloc();
	for (int d = 0; d < geo.NDIR; d++) {
		if (d != geo.NDIR / 2) {
			for (int j = 0; j < geo.H_NX_XM4; j++) {
				for (int k = 0; k < geo.H_NX_YM4; k++) {
					for (int l = 0; l < geo.H_NX_ZM4; l++) {
						const int i = geo.to_index(j + 2, k + 2, l + 2);
						const auto er = Q[er_i][d][i];
						static constexpr auto lc = geo.levi_civita();
						for (int n = 0; n < geo.NANGMOM; n++) {
							for (int m = 0; m < NDIM; m++) {
								for (int l = 0; l < NDIM; l++) {
									Q[wx_i + n][d][i] += lc[n][m][l] * (X[m][i] + 0.5 * xloc[d][m] * dx) * Q[fx_i + l][d][i];
								}
							}
							Q[wx_i + n][d][i] *= er;
						}
						for (int dim = 0; dim < NDIM; dim++) {
							Q[fx_i + dim][d][i] *= er;
						}
					}
				}
			}
		}
	}
}

template<int NDIM>
template<int INX>
void radiation_physics<NDIM>::analytic_solution(test_type test, hydro::state_type &U, const hydro::x_type &X,
		safe_real time) {
	static const cell_geometry<NDIM, INX> geo;
}

template<int NDIM>
template<int INX>
std::vector<typename hydro_computer<NDIM, INX, radiation_physics<NDIM>>::bc_type> radiation_physics<NDIM>::initialize(
		radiation_physics<NDIM>::test_type t, hydro::state_type &U, hydro::x_type &X) {
	static const cell_geometry<NDIM, INX> geo;

	std::vector<typename hydro_computer<NDIM, INX, radiation_physics<NDIM>>::bc_type> bc(2 * NDIM);

	for (int i = 0; i < 2 * NDIM; i++) {
		bc[i] = hydro_computer<NDIM, INX, radiation_physics<NDIM>>::OUTFLOW;
	}

	for (int dim = 0; dim < NDIM; dim++) {
		X[dim].resize(geo.H_N3);
	}
	for (int f = 0; f < nf_; f++) {
		U[f].resize(geo.H_N3, 0.0);
	}

	const safe_real dx = 1.0 / INX;

	for (int i = 0; i < geo.H_N3; i++) {
		int k = i;
		int j = 0;
		for (int dim = 0; dim < NDIM; dim++) {
			X[NDIM - 1 - dim][i] = (((k % geo.H_NX) - geo.H_BW) + 0.5) * dx - 0.5;
			k /= geo.H_NX;
			j++;
		}
	}
	for (int i = 0; i < geo.H_N3; i++) {
		double xsum = 0.0;
		for (int dim = 0; dim < NDIM; dim++) {
			xsum += X[dim][i];
		}
		if (xsum < 0.000001) {
			U[er_i][i] = 1.0;
		} else {
			U[er_i][i] = 1.0e-1;
		}
		U[fx_i][i] = 0.0;
	}

	return bc;
}

template<int NDIM>
template<int INX>
void radiation_physics<NDIM>::enforce_outflows(hydro::state_type &U, const hydro::x_type &X, int face) {
	std::array<int, 3> lb, ub;
	static const cell_geometry<NDIM, INX> geo;

	for (int dim = 0; dim < NDIM; dim++) {
		lb[dim] = 0;
		ub[dim] = geo.H_N3;
	}
	for (int dim = NDIM; dim < 3; dim++) {
		lb[dim] = 0;
		ub[dim] = 1;
	}
	if (face % 2 == 0) {
		lb[face / 2] = 0;
		ub[face / 2] = geo.H_BW;
	} else {
		lb[face / 2] = geo.H_NX - geo.H_BW;
		ub[face / 2] = geo.H_NX;
	}
	for (int j = lb[0]; j < ub[0]; j++) {
		for (int k = lb[1]; k < ub[1]; k++) {
			for (int l = lb[2]; l < ub[2]; l++) {
				const int i = geo.to_index(j, k, l);
				constexpr auto er_floor = 1.0e-10;
				for (int dim = 0; dim < NDIM; dim++) {
//					U[fx_i + dim][i] = 0.0;
				}
//				U[er_i][i] = er_floor;
			}
		}
	}
}

#endif /* OCTOTIGER_UNITIGER_radiation_physics_IMPL_HPP_ */

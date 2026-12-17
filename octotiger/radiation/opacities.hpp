//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#ifndef SRC_RADIATION_OPACITIES_HPP_
#define SRC_RADIATION_OPACITIES_HPP_

#include "octotiger/grid.hpp"
#include "octotiger/options.hpp"
#include "octotiger/physcon.hpp"
#include "octotiger/safe_math.hpp"
#include "octotiger/test_problems/radiation/static.hpp"
#include "octotiger/test_problems/radiation/shocks.hpp"

template<class U>
U temperature(U rho, U e, U mmw) {
	// e is the thermal energy density, with any degeneracy energy removed.
	const auto& pc = physcon();
	return U((grid::get_fgamma() - 1.0) * pc.mh / pc.kb) * mmw * (e / rho);
}

// The opacity fits take density in g/cm^3 and temperature in Kelvin.
// Convert their inverse lengths back to the grid's inverse length unit.
template<class U>
U kappa_R(U rho, U e, U mmw, real X, real Z, U* scattering = nullptr) {
	if (scattering) *scattering = U(0.);
	if (opts().problem == MARSHAK) {
		return MARSHAK_OPAC;
	}
	const auto p = opts().problem;
	if (radiation_shock(p)) return rho * shock_opacity;
	if (static_radiation(p)) {
		const U extinction = p == RADIATION_GAUSSIAN_PULSE ? U(radiation_static::gaussian_chi) :
			rho * radiation_static::sphere_extinction(1.);
		if (scattering) *scattering = p == RADIATION_GAUSSIAN_PULSE ? extinction :
			extinction * (1. - radiation_static::absorption_fraction(p));
		return extinction;
	}
	const U T = temperature(rho, e, mmw);
	const real cm = opts().code_to_cm;
	const U rho_cgs = rho * (opts().code_to_g / (cm * cm * cm));
	const U f1 = T * T + U(2.7e+11) * rho_cgs;
	const U f2 = U(1.0) + std::pow(T / U(4.5e+8), U(0.86));
	const U k_ff_bf = U(4.0e+25) * (U(1) + X) * (Z + U(0.001)) * rho_cgs * POWER(SQRT(INVERSE(T)), U(7));
	const U k_T = (U(1.0) + X) * U(0.2) * T * T / (f1 * f2);
	if (scattering) *scattering = (cm * rho_cgs) * k_T;
	return (cm * rho_cgs) * (k_ff_bf + k_T);
}

template<class U>
U kappa_p(U rho, U e, U mmw, real X, real Z) {
	if (opts().problem == MARSHAK) {
		return MARSHAK_OPAC;
	}
	const auto p = opts().problem;
	if (radiation_shock(p)) return rho * shock_opacity;
	if (static_radiation(p)) {
		return p == RADIATION_GAUSSIAN_PULSE ? U(0.) :
			rho * (radiation_static::absorption_fraction(p) * radiation_static::sphere_extinction(1.));
	}
	const U T = temperature(rho, e, mmw);
	const real cm = opts().code_to_cm;
	const U rho_cgs = rho * (opts().code_to_g / (cm * cm * cm));
	const U k_ff_bf = U(30.262) * U(4.0e+25) * (U(1) + X) * (Z + U(0.0001)) * rho_cgs * POWER(SQRT(INVERSE(T)), U(7));
	return (cm * rho_cgs) * k_ff_bf;
}

template<class U>
U B_p(U rho, U e, U mmw) {
	if (opts().problem == MARSHAK) {
		return U((physcon().c / 4.0 / M_PI)) * e;
	} else {
		const U T = temperature(rho, e, mmw);
		return (U(physcon().sigma) / U(M_PI)) * T * T * T * T;
	}
}

template<class U>
U dB_p_de(U rho, U e, U mmw) {
	if (opts().problem == MARSHAK) {
		return U((physcon().c / 4.0 * M_PI));
	} else {
		if (e == U(0)) {
			return U(0);
		} else {
			return 4.0 * B_p(rho, e, mmw) / e;
		}
	}
}

#endif /* SRC_RADIATION_OPACITIES_HPP_ */

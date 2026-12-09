//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#ifndef SRC_RADIATION_OPACITIES_HPP_
#define SRC_RADIATION_OPACITIES_HPP_

#include <array>

#include "octotiger/options.hpp"
#include "octotiger/physcon.hpp"
#include "octotiger/safe_math.hpp"

template<class U>
U temperature(U rho, U e, U) {
	return SQRT(SQRT(e / rho));
}

// Inverse-length Planck/energy and Rosseland/flux means. Both use the
// same temperature and free-free factor during the implicit iteration.
template<class U>
std::array<U, 2> grey_opacities(U rho, U e, U mmw, real X, real Z) {
	if (opts().problem == MARSHAK) {
		return {U(MARSHAK_OPAC), U(MARSHAK_OPAC)};
	}
	const U T = temperature(rho, e, mmw);
	const U inv_T = INVERSE(T);
	const U kramers = U(4.0e+25) * (U(1) + X) * rho * rho *
		(inv_T * inv_T * inv_T) * SQRT(inv_T);
	const U T2 = T * T;
	const U scattering = (U(1) + X) * U(0.2) * rho * T2 /
		((T2 + U(2.7e+11) * rho) * (U(1) + std::pow(T / U(4.5e+8), U(0.86))));
	return {U(30.262) * (Z + U(0.0001)) * kramers,
		(Z + U(0.001)) * kramers + scattering};
}

template<class U>
U kappa_R(U rho, U e, U mmw, real X, real Z) {
	return grey_opacities(rho, e, mmw, X, Z)[1];
}

template<class U>
U kappa_p(U rho, U e, U mmw, real X, real Z) {
	return grey_opacities(rho, e, mmw, X, Z)[0];
}

// The material law T^4 = e/rho makes B linear in the thermal energy density.
template<class U>
U dB_p_de(U rho, U, U) {
	if (opts().problem == MARSHAK) {
		return U(physcon().c / (4.0 * M_PI));
	}
	return U(physcon().sigma / M_PI) / rho;
}

template<class U>
U B_p(U rho, U e, U mmw) {
	return dB_p_de(rho, e, mmw) * e;
}

#endif /* SRC_RADIATION_OPACITIES_HPP_ */

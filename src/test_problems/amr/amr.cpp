//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "octotiger/test_problems/amr/amr.hpp"

#include "octotiger/defs.hpp"
#include "octotiger/options.hpp"

#include <cmath>
#include <fstream>
#include <iostream>
#include <vector>


bool refine_test_amr(integer level, integer max_level, real x, real y, real z, std::vector<real> const& U,
		std::array<std::vector<real>, NDIM> const& dudx) {
	if (level >= max_level) {
		return false;
	} else {
		if (x > 1.0e-20) {
			return true;
		} else {
			return false;
		}
	}

}


real amr_test_analytic(real x, real y, real z) {
	// Primitive WENO prolongation requires positive gas density throughout
	// the domain and its physical extension. Keep the same unit gradient.
	return opts().hydro_reconstruction == "legacy" ? y : (1.0 + 2.0*opts().xscale) + y;
}

std::vector<real> amr_test(real x, real y, real z, real) {
	std::vector<real> u(opts().n_fields, real(0));
	u[rho_i] = u[spc_i] = amr_test_analytic(x,y,z);
	if (opts().hydro_reconstruction != "legacy") u[egas_i] = u[tau_i] = 1.0;
	return u;
}

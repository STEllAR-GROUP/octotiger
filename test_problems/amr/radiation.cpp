//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "octotiger/grid.hpp"
#include "octotiger/radiation/rad_grid.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

namespace {
enum class profile { steep, admissible, oblique, turning };

struct state {
	real energy, normal, tangent;
};

struct stencil {
	state outer, center, inner;
};

stencil coarse_stencil(profile test) {
	// Each state contains E and the normal and tangential components of F/c.
	switch (test) {
	case profile::steep:
		return {{4., 1.99, 0.}, {2., 1.99, 0.}, {1., 0., 0.}};
	case profile::admissible:
		return {{4., 0., 0.}, {2., 0., 0.}, {1., 0., 0.}};
	case profile::oblique:
		return {{4., 1.6, 1.66}, {2., 1.6, 1.16}, {1., 0., .66}};
	case profile::turning:
		return {{1., 0., -.99}, {1., .96, 0.}, {1., 0., .99}};
	}
	throw std::runtime_error("Unknown radiation AMR test profile");
}

void check_face(rad_grid &coarse, rad_grid &fine, int d, int sign, profile test) {
	const auto u = coarse_stencil(test);
	const auto c = physcon().c / opts().clight_retard;
	const auto fn = rad_grid::fx_i + d;
	const auto ft = rad_grid::fx_i + (d + 1) % NDIM;
	const auto require = [&](bool condition, const char *message) {
		if (!condition) {
			throw std::runtime_error(std::string("Radiation AMR ") + (sign < 0 ? '-' : '+') + "xyz"[d] + ": " + message);
		}
	};
	const auto fill = [&](rad_grid &g, int i, int j, int k, const state &v) {
		g.set_field(v.energy, rad_grid::er_i, i, j, k);
		g.set_field(-sign * c * v.normal, fn, i, j, k);
		g.set_field(c * v.tangent, ft, i, j, k);
		g.set_field(0., rad_grid::fx_i + (d + 2) % NDIM, i, j, k);
	};

	// In the steep profile, energy falls from 4 to 2 to 1 moving inward. All three
	// states satisfy |F| <= cE, but independent slopes give E = 1.625
	// at the innermost ghost with the full normal flux still present.
	for (int i = 0; i < RAD_NX; ++i) {
		for (int j = 0; j < RAD_NX; ++j) {
			for (int k = 0; k < RAD_NX; ++k) {
				const int p[] = {i, j, k};
				const int s = (sign < 0 ? p[d] : RAD_NX - 1 - p[d]) - (RAD_BW - 1);
				fill(coarse, i, j, k, s < 0 ? u.outer : s == 0 ? u.center : u.inner);
				fill(fine, i, j, k, u.inner);
			}
		}
	}

	geo::direction dir;
	dir.set(d == 0 ? sign : 0, d == 1 ? sign : 0, d == 2 ? sign : 0);
	std::array<integer, NDIM> lo, hi;
	get_boundary_size(lo, hi, dir, OUTER, INX / 2, H_BW);
	for (int a = 0; a < NDIM; ++a) {
		const int offset = (a == d && sign > 0) ? INX / 2 : 0;
		lo[a] = std::max(lo[a] - 1, integer(0)) + offset;
		hi[a] = std::min(hi[a] + 1, integer(HS_NX)) + offset;
	}
	fine.clear_amr();
	fine.set_rad_amr_boundary(coarse.get_subset(lo, hi), dir);
	fine.complete_rad_amr_boundary();

	// Check a complete octet, including both normal layers of siblings.
	const int mid = RAD_BW + (INX / 4) * 2;
	int p[] = {mid, mid, mid};
	const auto sample = [&](int f) { return fine.get_field(f, p[0], p[1], p[2]); };
	real sum_e = 0., sum_n = 0., sum_t = 0.;
	for (int q = 0; q < NCHILD; ++q) {
		const bool inner = q & 1;
		p[d] = sign < 0 ? RAD_BW - 2 + inner : RAD_BW + INX + 1 - inner;
		p[(d + 1) % NDIM] = mid + ((q >> 1) & 1);
		p[(d + 2) % NDIM] = mid + (q >> 2);
		const auto e = sample(rad_grid::er_i);
		const auto n = sample(fn) / c;
		const auto t = sample(ft) / c;
		require(e > 0. && std::hypot(n, t) <= e, "nonphysical ghost");
		if (test == profile::turning) {
			require(e == 1. && std::abs(t - (inner ? .2475 : -.2475)) < 1.e-13, "changed physical ghost");
		} else {
			require(inner ? e < 2. : e > 2., "lost energy slope");
		}
		if (test == profile::admissible) {
			require(e == (inner ? 1.625 : 2.375), "changed admissible interpolation");
		}
		if (test == profile::oblique) {
			require(std::abs(t - u.center.tangent - (e - 2.) / 3.) < 1.e-13, "inconsistent slope scaling");
		}
		sum_e += e;
		sum_n += n;
		sum_t += t;
	}
	require(std::abs(sum_e / NCHILD - u.center.energy) < 1.e-13 &&
		std::abs(sum_n / NCHILD + sign * u.center.normal) < 1.e-13 &&
		std::abs(sum_t / NCHILD - u.center.tangent) < 1.e-13, "changed coarse average");

	fine.store();
	fine.compute_flux(0.);
	lo.fill(RAD_BW);
	hi.fill(RAD_BW + INX);
	lo[d] = sign < 0 ? RAD_BW : RAD_BW + INX;
	hi[d] = lo[d] + 1;
	const auto flux = fine.get_flux_restrict(lo, hi, d);
	// The packet is field-major. Check radiation energy and all three fluxes.
	constexpr auto count = (rad_grid::fz_i + 1) * INX * INX / 4;
	require(flux.size() >= count &&
		std::all_of(flux.begin(), flux.begin() + count, [](real f) { return std::isfinite(f); }), "nonfinite restricted flux");
	fine.advance(.01, 1.);
	p[d] = sign < 0 ? RAD_BW : RAD_BW + INX - 1;
	require(std::isfinite(sample(fn)), "nonfinite first interior cell");
}
}

void test_radiation_amr() {
	grid coords(.5, {0., 0., 0.});
	rad_grid coarse(1.), fine(.5);
	fine.set_X(coords.get_X());
	for (int d = 0; d < NDIM; ++d) {
		for (int sign : {-1, 1}) {
			check_face(coarse, fine, d, sign, profile::steep);
		}
	}
	check_face(coarse, fine, 0, -1, profile::admissible);
	const auto retard = opts().clight_retard;
	opts().clight_retard = 2.;
	check_face(coarse, fine, 0, 1, profile::oblique);
	// Both ghost siblings (.96, +/- .2475) are admissible. Componentwise
	// PPM toward (0, .99) produces (.96, .721875), outside the M1 cone.
	check_face(coarse, fine, 0, -1, profile::turning);
	opts().clight_retard = retard;
	radiation_physics<NDIM>::set_clight(physcon().c / retard);
}

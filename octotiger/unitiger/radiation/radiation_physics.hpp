//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#ifndef OCTOTIGER_UNITIGER_radiation_physics_HPP_
#define OCTOTIGER_UNITIGER_radiation_physics_HPP_

#include "octotiger/unitiger/safe_real.hpp"
#include "octotiger/test_problems/blast.hpp"
#include "octotiger/test_problems/exact_sod.hpp"

#include <cmath>
#include <limits>

template<int NDIM>
struct radiation_physics {

	static constexpr char const *field_names3[] = { "er", "fx", "fy", "fz" };
	static constexpr char const *field_names2[] = { "er", "fx", "fy" };
	static constexpr char const *field_names1[] = { "er", "fx" };
	static constexpr int er_i = 0;
	static constexpr int fx_i = 1;
	static constexpr int fy_i = 2;
	static constexpr int fz_i = 3;

	enum test_type {
		CONTACT
	};

	static std::string get_test_type_string(test_type t) {
		switch (t) {
		case CONTACT:
			return "CONTACT";
		default:
			return "OCTOTIGER";
		}
	}

	static int field_count();

	static bool contact_field(int f) {
		return false;
	}

	template<int INX>
	static const std::vector<std::vector<double>>& find_contact_discs(const hydro::state_type &U) {
		static std::vector<std::vector<double>> a;
		return a;
	}

	template<int INX>
	static void physical_flux(const std::vector<safe_real> &U, std::vector<safe_real> &F, int dim, safe_real &am, safe_real &ap, std::array<safe_real, NDIM> &x,
			std::array<safe_real, NDIM> &vg);

	template<int INX>
	static void post_process(hydro::state_type &U, safe_real dx);

	template<int INX>
	static void source(hydro::state_type &dudt, const hydro::state_type &U, const hydro::flux_type &F, const hydro::x_type X, safe_real omega, safe_real dx);

	template<int INX>
	static void enforce_outflows(hydro::state_type &U, const hydro::x_type &X, int face);

	/*** Reconstruct uses this - GPUize****/
	template<int INX>
	static hydro::state_type const &pre_recon(hydro::state_type const &U, hydro::x_type const &X, safe_real omega);
	/*** Reconstruct uses this - GPUize****/
	template<int INX>
	static void post_recon(std::vector<std::vector<std::vector<safe_real>>> &Q, hydro::x_type const &X, safe_real omega);
	template<int INX>
	using comp_type = hydro_computer<NDIM, INX, radiation_physics<NDIM>>;

	template<int INX>
	std::vector<typename comp_type<INX>::bc_type> initialize(test_type t, hydro::state_type &U, hydro::x_type &X);

	template<int INX>
	static void analytic_solution(test_type test, hydro::state_type &U, const hydro::x_type &X, safe_real time);


	// Component-wise interpolation can overshoot the M1 flux bound. Preserve
	// direction and leave a few ulps for rounding when rescaling the vector.
	template<class... Components>
	static void limit_flux(double limit, Components&... flux) {
		static_assert(sizeof...(flux) == NDIM);
		const double norm2 = ((flux * flux) + ...);
		if (norm2 > limit * limit) {
			const double scale = (1.0 - 2.0 * std::numeric_limits<double>::epsilon()) * limit / std::sqrt(norm2);
			((flux *= scale), ...);
		}
	}

	// Across a severe front the pressure flux can deliver a large impulse
	// without enough energy for its recoil. Retain the original HLL flux
	// if either cell's flux would be inadmissible in its neighbor.
	static bool resolved_face(const hydro::state_type& U, int left, int right) {
		const auto bright = U[er_i][left] > U[er_i][right] ? left : right;
		const auto faint = std::min(U[er_i][left], U[er_i][right]);
		// Even if both cells start at rest, a planar isotropic step gives
		// |delta F|/c = CFL * |delta E|/6 from the HLL pressure flux.
		// Test that impulse at the maximum directional CFL of 1/3.
		if (U[er_i][bright] - faint > 18.0 * faint) return false;
		const auto cap = clight * faint;
		safe_real f2 = 0.0;
		for (int d = 0; d < NDIM; ++d) {
			const auto f = U[fx_i + d][bright];
			f2 += f * f;
		}
		return f2 <= cap * cap;
	}

	static void set_clight(safe_real r) {
		clight = r;
	}

private:
	static int nf_;
	static thread_local safe_real clight;

};

template<int NDIM>
thread_local safe_real radiation_physics<NDIM>::clight = 1.0;

template<int NDIM>
int radiation_physics<NDIM>::nf_ = 1 + NDIM;

#endif /* OCTOTIGER_UNITIGER_radiation_physics_HPP_ */

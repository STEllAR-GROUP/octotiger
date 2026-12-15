//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#ifndef HYDRO_IMPL_HPP_
#define HYDRO_IMPL_HPP_



#include "octotiger/unitiger/unitiger.hpp"
#include "octotiger/unitiger/physics.hpp"

template<int NDIM, int INX, class PHYS>
hydro_computer<NDIM, INX, PHYS>::hydro_computer() {
	nf_ = PHYS::field_count();

	experiment = 0;
	for( int f = 0; f < nf_; f++) {
		smooth_field_.push_back(false);
		disc_detect_.push_back(false);
	}
	bc_.resize(2*NDIM,OUTFLOW);
}

template<int NDIM, int INX, class PHYS>
void hydro_computer<NDIM, INX, PHYS>::use_smooth_recon(int field) {
	smooth_field_[field] = true;
}

template<int NDIM, int INX, class PHYS>
void hydro_computer<NDIM, INX, PHYS>::use_disc_detect(int field) {
	disc_detect_[field] = true;
}



template<int NDIM, int INX, class PHYS>
void hydro_computer<NDIM, INX, PHYS>::post_process(hydro::state_type &U, const hydro::state_type& X, safe_real dx) {
	PHYS p;
	p.template post_process < INX > (U, X, dx);
}

template<int NDIM, int INX, class PHYS>
std::vector<safe_real>  hydro_computer<NDIM, INX, PHYS>::get_field_sums(const hydro::state_type &U, safe_real dx) {
	std::vector<safe_real> sums;
	sums.reserve(nf_);
	const auto& indices = this->get_indexes(geo::H_BW, geo::NDIR / 2);
	const auto volume = NDIM == 3 ? dx * dx * dx : (NDIM == 2 ? dx * dx : dx);
	for( int f = 0; f < nf_; f++) {
		if (!PHYS::is_output_field(f)) {
			continue;
		}
		safe_real sum = 0.0;
		for (auto i : indices) {
			sum += U[f][i];
		}
		sums.push_back(sum * volume);
	}
	return sums;
}

template<int NDIM, int INX, class PHYS>
std::vector<safe_real>  hydro_computer<NDIM, INX, PHYS>::get_field_mags(const hydro::state_type &U, safe_real dx) {
	std::vector<safe_real> sums;
	sums.reserve(nf_);
	const auto& indices = this->get_indexes(geo::H_BW, geo::NDIR / 2);
	const auto volume = NDIM == 3 ? dx * dx * dx : (NDIM == 2 ? dx * dx : dx);
	for( int f = 0; f < nf_; f++) {
		if (!PHYS::is_output_field(f)) {
			continue;
		}
		safe_real sum = 0.0;
		for (auto i : indices) {
			sum += std::abs(U[f][i]);
		}
		sums.push_back(sum * volume);
	}
	return sums;
}

#endif /* IMPL_HPP_ */

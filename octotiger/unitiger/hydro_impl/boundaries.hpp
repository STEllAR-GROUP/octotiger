//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.t

#pragma once

#include <algorithm>

template<int NDIM, int INX, class PHYS>
void hydro_computer<NDIM, INX, PHYS>::boundaries(hydro::state_type &U, hydro::x_type const &) {

	constexpr int first = geo::H_BW;
	constexpr int end = first + INX;
	for (auto &field : U) {
		// Fill one axis at a time. Include earlier axes' ghosts so edges and
		// corners inherit the correct wrap or outflow on every face.
		auto fill_faces = [&](int dim, int base, int count) {
			const int stride = geo::H_DN[dim];
			for (int g = 0; g < first; ++g) {
				const int lo = bc_[2 * dim] == OUTFLOW ? first : INX + g;
				const int hi = bc_[2 * dim + 1] == OUTFLOW ? end - 1 : first + g;
				std::copy_n(&field[base + lo * stride], count, &field[base + g * stride]);
				std::copy_n(&field[base + hi * stride], count, &field[base + (end + g) * stride]);
			}
		};

		if constexpr (NDIM == 1) {
			fill_faces(0, 0, 1);
		} else if constexpr (NDIM == 2) {
			fill_faces(0, first, INX);
			for (int i = 0; i < geo::H_NX; ++i) {
				fill_faces(1, geo::to_index(i, 0, 0), 1);
			}
		} else {
			for (int j = first; j < end; ++j) {
				fill_faces(0, geo::to_index(0, j, first), INX);
			}
			for (int i = 0; i < geo::H_NX; ++i) {
				fill_faces(1, geo::to_index(i, 0, first), INX);
				for (int j = 0; j < geo::H_NX; ++j) {
					fill_faces(2, geo::to_index(i, j, 0), 1);
				}
			}
		}
	}
	for (int b = 0; b < 2 * NDIM; b++) {
		if (bc_[b] == OUTFLOW) {
			const auto dim = b / 2;
			const auto dir = (b % 2) ? 1 : -1;
			physics < NDIM > ::template enforce_outflow<INX>(U, dim, dir);
		}
	}
}

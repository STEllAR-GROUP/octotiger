//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "octotiger/common_kernel/quartic_terms.hpp"
#include "octotiger/common_kernel/quartic_dispatch.hpp"
#include <numeric>
#include <mutex>
#include "octotiger/common_kernel/interaction_constants.hpp"
#include "octotiger/common_kernel/interactions_iterators.hpp"
#include "octotiger/common_kernel/kernel_simd_types.hpp"
#include "octotiger/grid.hpp"
#include "octotiger/grid_flattened_indices.hpp"
#include "octotiger/grid_fmm.hpp"
#include "octotiger/options.hpp"
#include "octotiger/physcon.hpp"
#include "octotiger/profiler.hpp"
#include "octotiger/real.hpp"
#include "octotiger/simd_legacy.hpp"
#include "octotiger/space_vector.hpp"
#include "octotiger/stf_multipole.hpp"
#include "octotiger/multipole_interactions/kernel/compute_kernel_templates.hpp"
#include "octotiger/taylor.hpp"

#include <hpx/include/parallel_for_loop.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

extern taylor<4, real> factor;
extern taylor<4, m2m_vector> factor_half_v;
extern taylor<4, m2m_vector> factor_sixth_v;

template <>
inline void taylor<5, simd_vector>::set_basis(const std::array<simd_vector, NDIM>& X) {
    constexpr integer N = 5;
    using T = simd_vector;
    // PROF_BEGIN;

    // also highly optimized

    // A is D in the paper in formula (6)
    taylor<N, T>& A = *this;

    const T r2 = sqr(X[0]) + sqr(X[1]) + sqr(X[2]);
    T r2inv = 0.0;
    for (volatile integer i = 0; i != simd_len; ++i) {
        if (r2[i] > 0.0) {
            r2inv[i] = ONE / std::max(r2[i], 1.0e-20);
        }
    }

    // parts of formula (6)
    const T d0 = -sqrt(r2inv);
    // parts of formula (7)
    const T d1 = -d0 * r2inv;
    // parts of formula (8)
    const T d2 = T(-3) * d1 * r2inv;
    // parts of  formula (9)
    const T d3 = T(-5) * d2 * r2inv;
    //     const T d4 = -T(7) * d3 * r2inv;

    // formula (6)
    A[0] = d0;

    // formula (7)
    for (integer i = taylor_sizes[0], a = 0; a != NDIM; ++a, ++i) {
        A[i] = X[a] * d1;
    }
    // formula (8)
    for (integer i = taylor_sizes[1], a = 0; a != NDIM; ++a) {
        T const Xad2 = X[a] * d2;
        for (integer b = a; b != NDIM; ++b, ++i) {
            A[i] = Xad2 * X[b];
        }
    }
    // formula (9)
    for (integer i = taylor_sizes[2], a = 0; a != NDIM; ++a) {
        T const Xad3 = X[a] * d3;
        for (integer b = a; b != NDIM; ++b) {
            T const Xabd3 = Xad3 * X[b];
            for (integer c = b; c != NDIM; ++c, ++i) {
                A[i] = Xabd3 * X[c];
            }
        }
    }

    // formula (19)

    // set the coefficients to zero that are calculated next
    for (integer i = taylor_sizes[3]; i != taylor_sizes[4]; ++i) {
        A[i] = ZERO;
    }

    auto const d22 = 2.0 * d2;
//     for (integer a = 0; a != NDIM; a++) {
//         auto const Xad2 = X[a] * d2;
//         auto const Xad3 = X[a] * d3;
//         A(a, a) += d1;
//         A(a, a, a) += Xad2;
//         A(a, a, a, a) += Xad3 * X[a] + d22;
//         for (integer b = a; b != NDIM; b++) {
//             auto const Xabd3 = Xad3 * X[b];
//             auto const Xbd3 = X[b] * d3;
//             A(a, a, b) += X[b] * d2;
//             A(a, b, b) += Xad2;
//             A(a, a, a, b) += Xabd3;
//             A(a, b, b, b) += Xabd3;
//             A(a, a, b, b) += d2;
//             for (integer c = b; c != NDIM; c++) {
//                 A(a, a, b, c) += Xbd3 * X[c];
//                 A(a, b, b, c) += Xad3 * X[c];
//                 A(a, b, c, c) += Xabd3;
//             }
//         }
//     }
    for (integer i = taylor_sizes[0]; i != taylor_sizes[1]; ++i) {
        A[to_aa[i]] += d1;
        integer const to_a_idx = to_a[i];
        A[to_aaa[i]] += X[to_a_idx] * d2;
        A[to_aaaa[i]] += sqr(X[to_a_idx]) * d3 + d22;
    }
    for (integer i = taylor_sizes[1]; i != taylor_sizes[2]; ++i) {
        integer const to_a_idx = to_a[i];
        integer const to_b_idx = to_b[i];
        auto const Xabd3 = X[to_a_idx] * X[to_b_idx] * d3;
        A[to_aab[i]] += X[to_b_idx] * d2;
        A[to_abb[i]] += X[to_a_idx] * d2;
        A[to_aaab[i]] += Xabd3;
        A[to_abbb[i]] += Xabd3;
        A[to_aabb[i]] += d2;
    }
    for (integer i = taylor_sizes[2]; i != taylor_sizes[3]; ++i) {
        integer const to_a_idx = to_a[i];
        integer const to_c_idx = to_c[i];
        auto const Xbd3 = X[to_b[i]] * d3;
        A[to_aabc[i]] += Xbd3 * X[to_c_idx];
        A[to_abbc[i]] += X[to_a_idx] * X[to_c_idx] * d3;
        A[to_abcc[i]] += X[to_a_idx] * Xbd3;
    }

    // PROF_END;
}

#ifdef OCTOTIGER_HAVE_GRAV_PAR
const auto for_loop_policy = hpx::execution::par;
#else
const auto for_loop_policy = hpx::execution::seq;
#endif

// why not lists per cell? (David)
// is a grid actually a cell? (David)
// what is the semantics of a space_vector? (David)

// non-root and non-leaf node (David)
static std::vector<interaction_type> ilist_n;
// monopole-monopole interactions? (David)
static std::vector<interaction_type> ilist_d;
// interactions of root node (empty list? boundary stuff?) (David)
static std::vector<interaction_type> ilist_r;
static std::vector<std::vector<boundary_interaction_type>> ilist_d_bnd(geo::direction::count());
static std::vector<std::vector<boundary_interaction_type>> ilist_n_bnd(geo::direction::count());
extern taylor<4, real> factor;

template<class T>
void load_multipole(taylor<4, T> &m, space_vector &c, const gravity_boundary_type &data, integer iter, bool monopole) {
	if (monopole) {
		m = T(0.0);
		m = T((*(data.m))[iter]);
	} else {
		const auto &moments = *data.M;
#pragma GCC ivdep
		for (int i = 0; i != 20; ++i) {
			m[i] = moments(i, iter);
		}
		const auto &centers = *data.x;
#pragma GCC ivdep
		for (integer d = 0; d != NDIM; ++d) {
			c[d] = centers(d, iter);
		}
	}
}

void find_eigenvectors(real q[3][3], real e[3][3], real lambda[3]) {

	real b0[3], b1[3], A, bdif;
	int iter = 0;
	for (int l = 0; l < 3; l++) {
		b0[0] = b0[1] = b0[2] = 0.0;
		b0[l] = 1.0;
		do {
			iter++;
			b1[0] = b1[1] = b1[2] = 0.0;
			for (int i = 0; i < 3; i++) {
				for (int m = 0; m < 3; m++) {
					b1[i] += q[i][m] * b0[m];
				}
			}
			A = sqrt(sqr(b1[0]) + sqr(b1[1]) + sqr(b1[2]));
			bdif = 0.0;
			for (int i = 0; i < 3; i++) {
				b1[i] = b1[i] / A;
				bdif += pow(b0[i] - b1[i], 2);
			}
			for (int i = 0; i < 3; i++) {
				b0[i] = b1[i];
			}

		} while (fabs(bdif) > 1.0e-14);
		for (int m = 0; m < 3; m++) {
			e[l][m] = b0[m];
		}
		for (int i = 0; i < 3; i++) {
			A += b0[i] * q[l][i];
		}
		lambda[l] = sqrt(A) / sqrt(sqr(e[l][0]) + sqr(e[l][1]) + sqr(e[l][2]));
	}

}

std::pair<space_vector, space_vector> grid::find_axis() const {

	real quad_moment[NDIM][NDIM];
	real eigen[NDIM][NDIM];
	real lambda[NDIM];
	space_vector this_com;
	real mtot = 0.0;
	for (integer i = 0; i != NDIM; ++i) {
		this_com[i] = 0.0;
		for (integer j = 0; j != NDIM; ++j) {
			quad_moment[i][j] = 0.0;
		}
	}

	auto &M = *M_ptr;
	auto &mon = *mon_ptr;
	const auto &com0 = *com_ptr[0];
	for (integer i = 0; i != G_NX; ++i) {
		for (integer j = 0; j != G_NX; ++j) {
			for (integer k = 0; k != G_NX; ++k) {
				const integer iii1 = gindex(i, j, k);
				const integer iii0 = gindex(i + H_BW, j + H_BW, k + H_BW);

				for (integer n = 0; n != NDIM; ++n) {
					real mass;
					if (is_leaf) {
						mass = mon[iii1];
					} else {
						mass = M(0, iii1);
					}
					this_com[n] += mass * com0(n, iii1);
					mtot += mass;
					for (integer m = 0; m != NDIM; ++m) {
						if (!is_leaf) {
							quad_moment[n][m] += multipole_component(M, multipole::index(n, m), iii1);
						}
						quad_moment[n][m] += mass * com0(n, iii1) * com0(m, iii1);
					}
				}
			}
		}
	}
	for (integer j = 0; j != NDIM; ++j) {
		this_com[j] /= mtot;
	}

	if (!is_leaf && M.components() == stf::component_count) {
		// Removing an isotropic trace preserves the principal axis. Shift the
		// matrix back to positive definite for the magnitude-based iteration.
		real bound = 0.0;
		for (integer i = 0; i != NDIM; ++i) {
			real row_sum = 0.0;
			for (integer j = 0; j != NDIM; ++j) row_sum += std::abs(quad_moment[i][j]);
			bound = std::max(bound, row_sum);
		}
		const real shift = bound == 0.0 ? 1.0 : 2.0 * bound;
		for (integer i = 0; i != NDIM; ++i) quad_moment[i][i] += shift;
	}
	find_eigenvectors(quad_moment, eigen, lambda);
	integer index;
	if (lambda[0] > lambda[1] && lambda[0] > lambda[2]) {
		index = 0;
	} else if (lambda[1] > lambda[2]) {
		index = 1;
	} else {
		index = 2;
	}
	space_vector rc;
	for (integer j = 0; j != NDIM; ++j) {
		rc[j] = eigen[index][j];
	}
	std::pair<space_vector, space_vector> pair { rc, this_com };

	return pair;
}

namespace {
namespace quartic = octotiger::fmm::quartic;

template<class Enumerate>
quartic::adjacency build_quartic_rows(Enumerate visit) {
	static_assert(G_N3 <= 65536, "interaction lists use 16-bit cell indices");
	quartic::adjacency rows;
	rows.offsets.assign(G_N3 + 1, 0);
	visit([&](unsigned target, unsigned) { ++rows.offsets[target+1]; });
	std::partial_sum(rows.offsets.begin(), rows.offsets.end(), rows.offsets.begin());
	rows.sources.resize(rows.offsets.back());
#ifndef NDEBUG
	std::fill(rows.sources.begin(), rows.sources.end(), UINT16_MAX);
#endif
	auto cursor = rows.offsets;
	visit([&](unsigned target, unsigned source) { rows.sources[cursor[target]++] = source; });
	return rows;
}

// Source indices in boundary rows follow the existing wire order. Both local
// and remote blocks therefore use the same cached lists on every solve.
const quartic::adjacency& quartic_rows(int dir, bool direct, bool root) {
	struct entry { std::once_flag once; quartic::adjacency rows; };
	constexpr int directions = geo::direction::count();
	static entry cache[4][directions+1];
	auto& slot = cache[(root ? 2 : 0) + (direct ? 1 : 0)][dir];
	std::call_once(slot.once, [&] {
		slot.rows = build_quartic_rows([&](auto pair) {
			if (root && direct) {
				// A single root leaf has no ancestor to supply its far interactions.
				for (unsigned t = 0; t < G_N3; ++t)
					for (unsigned s = 0; s < G_N3; ++s)
						if (s != t) pair(t,s);
			} else if (dir == directions) {
				for (auto& e : direct ? ilist_d : root ? ilist_r : ilist_n) {
					pair(e.first, e.second);
					pair(e.second, e.first);
				}
			} else {
				const auto& list = direct ? ilist_d_bnd[dir] : ilist_n_bnd[dir];
				for (unsigned i = 0; i < list.size(); ++i)
					for (auto target : list[i].first) pair(target, i);
			}
		});
	});
	return slot.rows;
}
}

void grid::compute_higher_order_interactions(gsolve_type type, const std::vector<neighbor_gravity_type>& neighbors) {
	constexpr int directions = geo::direction::count();
	std::array<quartic::input, directions+1> blocks;
	unsigned count = 0;
	const int extra = opts().fmm_higher_components();
	auto record_size = [extra](bool point) { return point ? 4 : 19 + extra; };
	auto add_block = [&](int dir, bool point, bool root, std::size_t offset) {
		blocks[count++] = {&quartic_rows(dir, is_leaf && point, root), static_cast<std::uint32_t>(offset), point};
	};
	add_block(directions, is_leaf, is_root, 0);
	std::size_t size = G_N3 * record_size(is_leaf);
	for (const auto& n : neighbors) {
		if (!n.data.M && !n.data.m) continue;
		add_block(n.direction, n.is_monopole, false, size);
		size += ilist_n_bnd[n.direction].size() * record_size(n.is_monopole);
	}
	fmm_field<1> packed(size);
	double* dest = packed.data();
	auto pack_cell = [&](const multipole_field* moments, const std::vector<real>* mass, std::size_t cell) {
		// Coordinates were written by the caller.
		dest += 3;
		if (mass) {
			*dest++ = (*mass)[cell];
		} else {
			quartic::pack_lower(dest, [&](int c) { return multipole_component(*moments, c, cell); });
			const auto first = moments->components() - extra;
			for (int c = 0; c < extra; ++c) dest[16+c] = (*moments)(first+c, cell);
			dest += 16 + extra;
		}
	};
	for (int cell = 0; cell < G_N3; ++cell) {
		for (int d = 0; d < 3; ++d) dest[d] = (*com_ptr[0])(d,cell);
		pack_cell(M_ptr.get(), is_leaf ? mon_ptr.get() : nullptr, cell);
	}
	const integer origin = hindex(H_BW,H_BW,H_BW);
	for (const auto& n : neighbors) {
		if (!n.data.M && !n.data.m) continue;
		const auto& list = ilist_n_bnd[n.direction];
		for (std::size_t i = 0; i < list.size(); ++i) {
			const auto cell = n.data.local_semaphore ? list[i].second : i;
			for (int d = 0; d < 3; ++d)
				dest[d] = n.is_monopole ? list[i].x[d]*dx + X[d][origin] : (*n.data.x)(d,cell);
			pack_cell(n.data.M.get(), n.data.m.get(), cell);
		}
	}
	const bool correct = type == RHO && opts().correct_am_grav;
	const int width = is_leaf ? 4 : 20 + extra, stride = width + (correct ? 3 : 0);
	fmm_field<1> output(G_N3 * stride);
	quartic::solve(blocks.data(),count,is_leaf,correct,is_root,packed,output);
	if (!is_leaf) L_higher.resize(G_N3, extra);
	for (int cell = 0; cell < G_N3; ++cell) {
		auto row = output.data() + cell*stride;
		for (int c = 0; c < std::min(width,20); ++c) L(c,cell) = row[c];
		if (!is_leaf) for (int c = 0; c < extra; ++c) L_higher(c,cell) = row[20+c];
		if (correct) for (int c = 0; c < 3; ++c) L_c(c,cell) = row[width+c];
	}
}

void grid::solve_gravity(gsolve_type type) {
	compute_multipoles(type);
	if (opts().fmm_expansion_degree >= 4) compute_higher_order_interactions(type, {});
	else compute_interactions(type);
	compute_expansions_in_place(type);
}

// constexpr int to_ab_idx_map3[3][3] = {
//     {  4,  5,  6  },
//     {  5,  7,  8  },
//     {  6,  8,  9  }
// };

// constexpr int cb_idx_map[6] = {
//      4,  5,  6,  7,  8,  9,
// };

// constexpr int to_abc_idx_map3[3][6] = {
//     {  10, 11, 12, 13, 14, 15, },
//     {  11, 13, 14, 16, 17, 18, },
//     {  12, 14, 15, 17, 18, 19, }
// };

// constexpr int to_abcd_idx_map3[3][10] = {
//     { 20, 21, 22, 23, 24, 25, 26, 27, 28, 29 },
//     { 21, 23, 24, 26, 27, 28, 30, 31, 32, 33 },
//     { 22, 24, 25, 27, 28, 29, 31, 32, 33, 34 }
// };

// constexpr int bcd_idx_map[10] = {
//     10, 11, 12, 13, 14, 15, 16, 17, 18, 19
// };

// constexpr int to_abc_idx_map6[6][3] = {
//     { 10, 11, 12 }, { 11, 13, 14 },
//     { 12, 14, 15 }, { 13, 16, 17 },
//     { 14, 17, 18 }, { 15, 18, 19 }
// };

// constexpr int ab_idx_map6[6] = {
//     4, 5, 6, 7, 8, 9
// };

namespace {
struct stf_interaction_cell {
	simd_vector position[NDIM];
	simd_vector moment[stf::component_count];
};

// Repeat the last real pair in unused SIMD lanes so every lane has valid
// positions and a nonzero target mass when computing the correction.
template<class GetIndex>
std::array<integer, simd_len> interaction_indices(integer count, GetIndex index) {
	std::array<integer, simd_len> cells;
	for (integer lane = 0; lane < simd_len; ++lane)
		cells[lane] = index(std::min(lane, count - 1));
	return cells;
}

void gather_stf_cell(stf_interaction_cell& cell, const std::array<integer, simd_len>& indices,
		const fmm_field<3>& centers, const multipole_field* moments, bool source) {
	for (integer d = 0; d < NDIM; ++d)
		for (integer lane = 0; lane < simd_len; ++lane)
			cell.position[d][lane] = centers(d, indices[lane]);
	if (!moments) return;
	for (integer lane = 0; lane < simd_len; ++lane)
		cell.moment[0][lane] = (*moments)(0, indices[lane]);
	// A target-only cell contributes just its mass and seven octupole entries.
	for (std::size_t c = source ? 1 : 9; c < stf::component_count; ++c)
		for (integer lane = 0; lane < simd_len; ++lane)
			cell.moment[c][lane] = (*moments)(c, indices[lane]);
}

template<int Components>
struct stf_interaction_result {
	simd_vector local[Components]{};
	simd_vector correction[NDIM]{};

	void evaluate(const stf_interaction_cell& target, const stf_interaction_cell& source, gsolve_type type) {
		using octotiger::fmm::multipole_interactions::compute_stf_interaction;
		const auto denominator = [](const simd_vector& r2, const simd_vector& floor) {
			auto value = Vc::max(r2, floor);
			// Match the reference basis, which excludes coincident centers.
			Vc::where(r2 == simd_vector(ZERO), value) = std::numeric_limits<real_type>::infinity();
			return value;
		};
		if (type == RHO) {
			compute_stf_interaction<true>(target.position, source.position, source.moment,
				local, denominator, correction, target.moment);
		} else {
			compute_stf_interaction<false>(target.position, source.position, source.moment,
				local, denominator);
		}
	}

	void add_to(fmm_field<20>& L, fmm_field<3>& L_c, const std::array<integer, simd_len>& indices,
			integer count, gsolve_type type) const {
		for (int c = 0; c < Components; ++c)
			for (integer lane = 0; lane < count; ++lane)
				L(c, indices[lane]) += local[c][lane];
		if (type == RHO)
			for (integer d = 0; d < NDIM; ++d)
				for (integer lane = 0; lane < count; ++lane)
					L_c(d, indices[lane]) += correction[d][lane];
	}
};
}

void grid::compute_stf_interactions(gsolve_type type, const std::vector<interaction_type>& list) {
	hpx::experimental::for_loop_strided(for_loop_policy, 0, list.size(), simd_len, [&](std::size_t offset) {
		const auto count = std::min<integer>(simd_len, list.size() - offset);
		const auto a = interaction_indices(count, [&](integer i) { return list[offset + i].first; });
		const auto b = interaction_indices(count, [&](integer i) { return list[offset + i].second; });
		stf_interaction_cell first, second;
		gather_stf_cell(first, a, *com_ptr[0], M_ptr.get(), true);
		gather_stf_cell(second, b, *com_ptr[0], M_ptr.get(), true);
		stf_interaction_result<20> ab, ba;
		ab.evaluate(first, second, type);
		ba.evaluate(second, first, type);
#ifdef OCTOTIGER_HAVE_GRAV_PAR
		std::lock_guard<hpx::spinlock> lock(*L_mtx);
#endif
		ab.add_to(L, L_c, a, count, type);
		ba.add_to(L, L_c, b, count, type);
	});
}

void grid::compute_stf_boundary_interactions(gsolve_type type, const geo::direction& dir,
		bool monopole, const gravity_boundary_type& data) {
	const auto& list = is_leaf && monopole ? ilist_d_bnd[dir] : ilist_n_bnd[dir];
	const integer origin = hindex(H_BW, H_BW, H_BW);
	hpx::experimental::for_loop(for_loop_policy, 0, list.size(), [&](std::size_t si) {
		const auto& entry = list[si];
		const auto cell = data.local_semaphore ? entry.second : si;
		stf_interaction_cell source;
		if (monopole) {
			source.moment[0] = (*data.m)[cell];
			std::fill_n(source.moment + 1, stf::component_count - 1, simd_vector(ZERO));
			for (integer d = 0; d < NDIM; ++d)
				source.position[d] = entry.x[d] * dx + X[d][origin];
		} else {
			for (std::size_t c = 0; c < stf::component_count; ++c)
				source.moment[c] = (*data.M)(c, cell);
			for (integer d = 0; d < NDIM; ++d)
				source.position[d] = (*data.x)(d, cell);
		}
		auto accumulate = [&](auto width) {
			for (std::size_t offset = 0; offset < entry.first.size(); offset += simd_len) {
				const auto count = std::min<integer>(simd_len, entry.first.size() - offset);
				const auto cells = interaction_indices(count, [&](integer i) { return entry.first[offset + i]; });
				stf_interaction_cell target;
				gather_stf_cell(target, cells, *com_ptr[0], width == 20 && type == RHO ? M_ptr.get() : nullptr, false);
				stf_interaction_result<decltype(width)::value> result;
				result.evaluate(target, source, type);
#ifdef OCTOTIGER_HAVE_GRAV_PAR
				std::lock_guard<hpx::spinlock> lock(*L_mtx);
#endif
				result.add_to(L, L_c, cells, count, type);
			}
		};
		if (is_leaf) accumulate(std::integral_constant<int, 4>{});
		else accumulate(std::integral_constant<int, 20>{});
	});
}

void grid::compute_interactions(gsolve_type type) {
	PROFILE();

	// calculating the contribution of all the inner cells
	// calculating the interaction

	auto &mon = *mon_ptr;
	// L stores the gravitational potential
	// L should be L, (10) in the paper
	// L_c stores the correction for angular momentum
	// L_c, (20) in the paper (Dominic)
	L.fill(ZERO);
	L_c.fill(ZERO);

	// Non-leaf nodes use taylor expansion
	// For leaf node, calculates the gravitational potential between two particles
	if (!is_leaf) {
		// Non-leaf means that multipole-multipole interaction (David)
		// Fetch the interaction list for the current cell (David)
		const auto &this_ilist = is_root ? ilist_r : ilist_n;
		if (M_ptr->components() == stf::component_count) {
			compute_stf_interactions(type, this_ilist);
			return;
		}
		const integer list_size = this_ilist.size();

		// Space vector is a vector pack (David)
		// Center of masses of each cell (com_ptr1 is the center of mass of the parent cell)
		const auto &com0 = *com_ptr[0];
		// Do 8 cell-cell interactions at the same time (simd.hpp) (Dominic)
		// This could lead to problems either on Haswell or on KNL as the number is hardcoded
		// (David)
		// It is unclear what the underlying vectorization library does, if simd_len > architectural
		// length (David)
		hpx::experimental::for_loop_strided(for_loop_policy, 0, list_size, simd_len, [&com0, &this_ilist, list_size, type, this](std::size_t li) {

			// dX is distance between X and Y
			// X and Y are the two cells interacting
			// X and Y store the 3D center of masses (per simd element, SoA style)
			std::array<simd_vector, NDIM> dX;
			std::array<simd_vector, NDIM> X;
			std::array<simd_vector, NDIM> Y;

			// m multipole moments of the cells
			taylor<4, simd_vector> m0;
			taylor<4, simd_vector> m1;
			// n angular momentum of the cells
			taylor<4, simd_vector> n0;
			taylor<4, simd_vector> n1;

			const auto &M = *M_ptr;

			// FIXME: replace with vector-pack gather-loads
			// TODO: only uses first 10 coefficients? ask Dominic
#ifndef __GNUG__
#pragma GCC ivdep
#endif
			for (integer i = 0; i != simd_len && integer(li + i) < list_size; ++i) {
				const integer iii0 = this_ilist[li + i].first;
				const integer iii1 = this_ilist[li + i].second;

				for (integer d = 0; d < NDIM; ++d) {
					// load the 3D center of masses
					X[d][i] = com0(d, iii0);
					Y[d][i] = com0(d, iii1);
				}

				// cell specific taylor series coefficients
				for (integer j = 0; j != taylor_sizes[3]; ++j) {
					m0[j][i] = M(j, iii1);
					m1[j][i] = M(j, iii0);
				}

				// RHO computes the gravitational potential based on the mass density
				// non-RHO computes the time derivative (hydrodynamics code V_t)
				if (type == RHO) {
					// this branch computes the angular momentum correction, (20) in the paper
					// divide by mass of other cell
					real const tmp1 = M(0, iii1) / M(0, iii0);
					real const tmp2 = M(0, iii0) / M(0, iii1);
					// calculating the coefficients for formula (M are the octopole moments)
					// the coefficients are calculated in (17) and (18)
					// TODO: Dominic
					for (integer j = taylor_sizes[2]; j != taylor_sizes[3]; ++j) {
						n0[j][i] = m0[j][i] - m1[j][i] * tmp1;
						n1[j][i] = m1[j][i] - m0[j][i] * tmp2;
					}
				}
			}

			if (type != RHO) {
#pragma GCC ivdep
			for (integer j = taylor_sizes[2]; j != taylor_sizes[3]; ++j) {
				n0[j] = ZERO;
				n1[j] = ZERO;
			}
		}

// distance between cells in all dimensions
#pragma GCC ivdep
			for (integer d = 0; d < NDIM; ++d) {
				dX[d] = X[d] - Y[d];
			}

			// R_i in paper is the dX in the code
			// D is taylor expansion value for a given X expansion of the gravitational
			// potential (multipole expansion)
			taylor<5, simd_vector> D;
			// A0, A1 are the contributions to L (for each cell)
			taylor<4, simd_vector> A0, A1;
			// B0, B1 are the contributions to L_c (for each cell)
			std::array<simd_vector, NDIM> BB0 = { simd_vector(ZERO), simd_vector(ZERO), simd_vector(ZERO) };
			std::array<simd_vector, NDIM> B1 = { simd_vector(ZERO), simd_vector(ZERO), simd_vector(ZERO) };

			// calculates all D-values, calculate all coefficients of 1/r (not the potential),
			// formula (6)-(9) and (19)
			D.set_basis(dX);

			// the following loops calculate formula (10), potential from A->B and B->A
			// (basically alternating)
			A0[0] = m0[0] * D[0];
			A1[0] = m1[0] * D[0];
			if (type != RHO) {
				for (integer i = taylor_sizes[0]; i != taylor_sizes[1]; ++i) {
					A0[0] -= m0[i] * D[i];
					A1[0] += m1[i] * D[i];
				}
			}
			for (integer i = taylor_sizes[1]; i != taylor_sizes[2]; ++i) {
				const auto tmp = D[i] * (factor[i] * HALF);
				A0[0] += m0[i] * tmp;
				A1[0] += m1[i] * tmp;
			}
			for (integer i = taylor_sizes[2]; i != taylor_sizes[3]; ++i) {
				const auto tmp = D[i] * (factor[i] * SIXTH);
				A0[0] -= m0[i] * tmp;
				A1[0] += m1[i] * tmp;
			}

//                 for (integer a = 0; a < NDIM; ++a) {
//                     A0(a) = m0() * D(a);
//                     A1(a) = -m1() * D(a);
//                     for (integer b = 0; b < NDIM; ++b) {
//                         if (type != RHO) {
//                             A0(a) -= m0(a) * D(a, b);
//                             A1(a) -= m1(a) * D(a, b);
//                         }
//                         for (integer c = b; c < NDIM; ++c) {
//                             const auto tmp1 = D(a, b, c) * (factor(c, b) * HALF);
//                             A0(a) += m0(c, b) * tmp1;
//                             A1(a) -= m1(c, b) * tmp1;
//                         }
//                     }
//                 }
			for (integer a = 0; a < NDIM; ++a) {
				int const *ab_idx_map = to_ab_idx_map3[a];
				int const *abc_idx_map = to_abc_idx_map3[a];

				A0(a) = m0() * D(a);
				A1(a) = -m1() * D(a);
				for (integer i = 0; i != 6; ++i) {
					if (type != RHO && i < 3) {
						A0(a) -= m0(a) * D[ab_idx_map[i]];
						A1(a) -= m1(a) * D[ab_idx_map[i]];
					}
					const integer cb_idx = cb_idx_map[i];
					const auto tmp1 = D[abc_idx_map[i]] * (factor[cb_idx] * HALF);
					A0(a) += m0[cb_idx] * tmp1;
					A1(a) -= m1[cb_idx] * tmp1;
				}
			}

			if (type == RHO) {
//                     for (integer a = 0; a != NDIM; ++a) {
//                         for (integer b = 0; b != NDIM; ++b) {
//                             for (integer c = b; c != NDIM; ++c) {
//                                 for (integer d = c; d != NDIM; ++d) {
//                                     const auto tmp = D(a, b, c, d) * (factor(b, c, d) * SIXTH);
//                                     B0[a] -= n0(b, c, d) * tmp;
//                                     B1[a] -= n1(b, c, d) * tmp;
//                                 }
//                             }
//                         }
//                     }
				for (integer a = 0; a != NDIM; ++a) {
					int const *abcd_idx_map = to_abcd_idx_map3[a];
					for (integer i = 0; i != 10; ++i) {
						const integer bcd_idx = bcd_idx_map[i];
						const auto tmp = D[abcd_idx_map[i]] * (factor[bcd_idx] * SIXTH);
						BB0[a] -= n0[bcd_idx] * tmp;
						B1[a] -= n1[bcd_idx] * tmp;
					}
				}
			}

//                 for (integer a = 0; a < NDIM; ++a) {
//                     for (integer b = a; b < NDIM; ++b) {
//                         A0(a, b) = m0() * D(a, b);
//                         A1(a, b) = m1() * D(a, b);
//                         for (integer c = 0; c < NDIM; ++c) {
//                             const auto& tmp = D(a, b, c);
//                             A0(a, b) -= m0(c) * tmp;
//                             A1(a, b) += m1(c) * tmp;
//                         }
//                     }
//                 }
			for (integer i = 0; i != 6; ++i) {
				int const *abc_idx_map6 = to_abc_idx_map6[i];

				integer const ab_idx = ab_idx_map6[i];
				A0[ab_idx] = m0() * D[ab_idx];
				A1[ab_idx] = m1() * D[ab_idx];
				for (integer c = 0; c < NDIM; ++c) {
					const auto &tmp = D[abc_idx_map6[c]];
					A0[ab_idx] -= m0(c) * tmp;
					A1[ab_idx] += m1(c) * tmp;
				}
			}

			for (integer i = taylor_sizes[2]; i != taylor_sizes[3]; ++i) {
				const auto &tmp = D[i];
				A1[i] = -m1[0] * tmp;
				A0[i] = m0[0] * tmp;
			}
#ifdef OCTOTIGER_HAVE_GRAV_PAR
                std::lock_guard<hpx::spinlock> lock(*L_mtx);
#endif

			for (integer i = 0; i != simd_len && i + li < list_size; ++i) {
				const integer iii0 = this_ilist[li + i].first;
				const integer iii1 = this_ilist[li + i].second;
#pragma GCC ivdep
				for (integer j = 0; j != taylor_sizes[3]; ++j) {
					L(j, iii0) += A0[j][i];
					L(j, iii1) += A1[j][i];
				}
				if (type == RHO) {
					for (integer j = 0; j != NDIM; ++j) {
						L_c(j, iii0) += BB0[j][i];
						L_c(j, iii1) += B1[j][i];
					}
				}
			}
		});
	} else {
		// first compute potential and the the three components of the force
		// vectorizing across the dimensions, therefore 1 component for the potential + 3
		// components for the force

		// Coefficients for potential evaluation? (David)
		alignas(64) double di0[8] = { 1. / dx, 1. / sqr(dx), 1. / sqr(dx), 1. / sqr(dx) };
		const v4sd d0(di0, Vc::Aligned);

		// negative of d0 because it's the force in the opposite direction
		alignas(64) double di1[8] = { 1. / dx, -1. / sqr(dx), -1. / sqr(dx), -1. / sqr(dx) };
		const v4sd d1(di1, Vc::Aligned);

		// Number of body-body interactions current leaf cell, probably includes interactions with
		// bodies in neighboring cells  (David)
		const integer dsize = ilist_d.size();

		// Iterate interaction description between bodies in the current cell and closeby bodies
		// (David)
		for (integer li = 0; li < dsize; ++li) {
			// Retrieve the interaction description for the current body (David)
			const auto &ele = ilist_d[li];
			// Extract the indices of the two interacting bodies (David)
			const integer iii0 = ele.first;
			const integer iii1 = ele.second;

			// fetch both interacting bodies (monopoles) (David)
			// broadcasts a single value
#if defined(OCTOTIGER_LEGACY_VC)
			const auto &four = ele.four;
#else
            v4sd four{ele.four[0], ele.four[1], ele.four[2], ele.four[3]};
#endif
			const auto a0 = mon[iii1] * four * d0;
			const auto a1 = mon[iii0] * four * d1;
			for (integer j = 0; j != 4; ++j) {
				L(j, iii0) += a0[j];
				L(j, iii1) += a1[j];
			}
		}
	}

}

void grid::compute_boundary_interactions(gsolve_type type, const geo::direction &dir, bool is_monopole, const gravity_boundary_type &mpoles) {
	PROFILE();
	if ((!is_monopole && mpoles.M->components() == stf::component_count) ||
			(!is_leaf && M_ptr->components() == stf::component_count)) {
		compute_stf_boundary_interactions(type, dir, is_monopole, mpoles);
		return;
	}
	if (!is_leaf) {
		if (!is_monopole) {
			compute_boundary_interactions_multipole_multipole(type, ilist_n_bnd[dir], mpoles);
		} else {
			compute_boundary_interactions_monopole_multipole(type, ilist_n_bnd[dir], mpoles);
		}
	} else {
		if (!is_monopole) {
			compute_boundary_interactions_multipole_monopole(type, ilist_n_bnd[dir], mpoles);
		} else {
			compute_boundary_interactions_monopole_monopole(type, ilist_d_bnd[dir], mpoles);
		}
	}
}

void grid::compute_boundary_interactions_multipole_multipole(gsolve_type type, const std::vector<boundary_interaction_type> &ilist_n_bnd,
		const gravity_boundary_type &mpoles) {
	PROFILE();

	auto &M = *M_ptr;
	auto &mon = *mon_ptr;

	const auto &com0 = *com_ptr[0];
	hpx::experimental::for_loop(for_loop_policy, 0, ilist_n_bnd.size(), [&mpoles, &com0, &ilist_n_bnd, type, this, &M](std::size_t si) {

		taylor<4, simd_vector> m0;
		taylor<4, simd_vector> n0;
		std::array<simd_vector, NDIM> dX;
		std::array<simd_vector, NDIM> X;
		space_vector Y;

		boundary_interaction_type const &bnd = ilist_n_bnd[si];
		integer index = (mpoles.local_semaphore != nullptr) ? bnd.second : si;

		load_multipole(m0, Y, mpoles, index, false);

		std::array<simd_vector, NDIM> simdY = { simd_vector(real(Y[0])), simd_vector(real(Y[1])), simd_vector(real(Y[2])), };

		const integer list_size = bnd.first.size();
		for (integer li = 0; li < list_size; li += simd_len) {
#ifndef __GNUG__
#pragma GCC ivdep
#endif
		for (integer i = 0; i != simd_len && li + i < list_size; ++i) {
			const integer iii0 = bnd.first[li + i];

			for (integer d = 0; d < NDIM; ++d) {
				X[d][i] = com0(d, iii0);
			}
			if (type == RHO) {

				real const tmp = m0()[i] / M(0, iii0);
				for (integer j = taylor_sizes[2]; j != taylor_sizes[3]; ++j) {
					n0[j][i] = m0[j][i] - M(j, iii0) * tmp;
				}
			}
		}
		if (type != RHO) {
#pragma GCC ivdep
		for (integer j = taylor_sizes[2]; j != taylor_sizes[3]; ++j) {
			n0[j] = ZERO;
		}
	}
#pragma GCC ivdep
		for (integer d = 0; d < NDIM; ++d) {
			dX[d] = X[d] - simdY[d];
		}

		taylor<5, simd_vector> D;
		taylor<4, simd_vector> A0;
		std::array<simd_vector, NDIM> BB0 = { simd_vector(0.0), simd_vector(0.0), simd_vector(0.0) };

		D.set_basis(dX);
		A0[0] = m0[0] * D[0];
		if (type != RHO) {
			for (integer i = taylor_sizes[0]; i != taylor_sizes[1]; ++i) {
				A0[0] -= m0[i] * D[i];
			}
		}
		for (integer i = taylor_sizes[1]; i != taylor_sizes[2]; ++i) {
			A0[0] += m0[i] * D[i] * (factor[i] * HALF);
		}
		for (integer i = taylor_sizes[2]; i != taylor_sizes[3]; ++i) {
			A0[0] -= m0[i] * D[i] * (factor[i] * SIXTH);
		}

//                 for (integer a = 0; a < NDIM; ++a) {
//                     A0(a) = m0() * D(a);
//                     for (integer b = 0; b < NDIM; ++b) {
//                         if (type != RHO) {
//                             A0(a) -= m0(a) * D(a, b);
//                         }
//                         for (integer c = b; c < NDIM; ++c) {
//                             const auto tmp = D(a, b, c) * (factor(c, b) * HALF);
//                             A0(a) += m0(c, b) * tmp;
//                         }
//                     }
//                 }
		for (integer a = 0; a < NDIM; ++a) {
			int const *ab_idx_map = to_ab_idx_map3[a];
			int const *abc_idx_map = to_abc_idx_map3[a];

			A0(a) = m0() * D(a);
			for (integer i = 0; i != 6; ++i) {
				if (type != RHO && i < 3) {
					A0(a) -= m0(a) * D[ab_idx_map[i]];
				}
				const integer cb_idx = cb_idx_map[i];
				const auto tmp = D[abc_idx_map[i]] * (factor[cb_idx] * HALF);
				A0(a) += m0[cb_idx] * tmp;
			}
		}

		if (type == RHO) {
//                     for (integer a = 0; a < NDIM; ++a) {
//                         for (integer b = 0; b < NDIM; ++b) {
//                             for (integer c = b; c < NDIM; ++c) {
//                                 for (integer d = c; d < NDIM; ++d) {
//                                     const auto tmp = D(a, b, c, d) * (factor(b, c, d) * SIXTH);
//                                     B0[a] -= n0(b, c, d) * tmp;
//                                 }
//                             }
//                         }
//                     }
			for (integer a = 0; a < NDIM; ++a) {
				int const *abcd_idx_map = to_abcd_idx_map3[a];
				for (integer i = 0; i != 10; ++i) {
					const integer bcd_idx = bcd_idx_map[i];
					const auto tmp = D[abcd_idx_map[i]] * (factor[bcd_idx] * SIXTH);
					BB0[a] -= n0[bcd_idx] * tmp;
				}
			}
		}

//                 for (integer a = 0; a < NDIM; ++a) {
//                     for (integer b = a; b < NDIM; ++b) {
//                         A0(a, b) = m0() * D(a, b);
//                         for (integer c = 0; c < NDIM; ++c) {
//                             A0(a, b) -= m0(c) * D(a, b, c);
//                         }
//                     }
//                 }
		for (integer i = 0; i != 6; ++i) {
			int const *abc_idx_map6 = to_abc_idx_map6[i];

			integer const ab_idx = ab_idx_map6[i];
			A0[ab_idx] = m0() * D[ab_idx];
			for (integer c = 0; c < NDIM; ++c) {
				A0[ab_idx] -= m0(c) * D[abc_idx_map6[c]];
			}
		}

		for (integer i = taylor_sizes[2]; i != taylor_sizes[3]; ++i) {
			A0[i] = m0[0] * D[i];
		}

#ifdef OCTOTIGER_HAVE_GRAV_PAR
                std::lock_guard<hpx::spinlock> lock(*L_mtx);
#endif
			for (integer i = 0; i != simd_len && i + li < list_size; ++i) {
				const integer iii0 = bnd.first[li + i];
#pragma GCC ivdep
				for (integer j = 0; j != taylor_sizes[3]; ++j) {
					L(j, iii0) += A0[j][i];
				}
				if (type == RHO) {
#pragma GCC ivdep
					for (integer j = 0; j != NDIM; ++j) {
						L_c(j, iii0) += BB0[j][i];
					}
				}
			}
		}
	});

}

void grid::compute_boundary_interactions_multipole_monopole(gsolve_type type, const std::vector<boundary_interaction_type> &ilist_n_bnd,
		const gravity_boundary_type &mpoles) {
	PROFILE();

	auto &M = *M_ptr;
	auto &mon = *mon_ptr;

	const auto &com0 = *com_ptr[0];
	hpx::experimental::for_loop(for_loop_policy, 0, ilist_n_bnd.size(), [&mpoles, &com0, &ilist_n_bnd, type, this](std::size_t si) {

		taylor<4, simd_vector> m0;
		taylor<4, simd_vector> n0;
		std::array<simd_vector, NDIM> dX;
		std::array<simd_vector, NDIM> X;
		space_vector Y;

		boundary_interaction_type const &bnd = ilist_n_bnd[si];
		const integer list_size = bnd.first.size();
		integer index = (mpoles.local_semaphore != nullptr) ? bnd.second : si;
		load_multipole(m0, Y, mpoles, index, false);

		std::array<simd_vector, NDIM> simdY = { simd_vector(real(Y[0])), simd_vector(real(Y[1])), simd_vector(real(Y[2])), };

		if (type == RHO) {
#pragma GCC ivdep
		for (integer j = taylor_sizes[2]; j != taylor_sizes[3]; ++j) {
			n0[j] = m0[j];
		}
	} else {
#pragma GCC ivdep
		for (integer j = taylor_sizes[2]; j != taylor_sizes[3]; ++j) {
			n0[j] = ZERO;
		}
	}
#pragma GCC ivdep
		for (integer li = 0; li < list_size; li += simd_len) {
			for (integer i = 0; i != simd_len && li + i < list_size; ++i) {
				const integer iii0 = bnd.first[li + i];

				for (integer d = 0; d < NDIM; ++d) {
					X[d][i] = com0(d, iii0);
				}
			}
#pragma GCC ivdep
		for (integer d = 0; d < NDIM; ++d) {
			dX[d] = X[d] - simdY[d];
		}

		taylor<5, simd_vector> D;
		taylor<2, simd_vector> A0;
		std::array<simd_vector, NDIM> BB0 = { simd_vector(0.0), simd_vector(0.0), simd_vector(0.0) };

		D.set_basis(dX);
		A0[0] = m0[0] * D[0];
		if (type != RHO) {
			for (integer i = taylor_sizes[0]; i != taylor_sizes[1]; ++i) {
				A0[0] -= m0[i] * D[i];
			}
		}
		for (integer i = taylor_sizes[1]; i != taylor_sizes[2]; ++i) {
			A0[0] += m0[i] * D[i] * (factor[i] * HALF);
		}
		for (integer i = taylor_sizes[2]; i != taylor_sizes[3]; ++i) {
			A0[0] -= m0[i] * D[i] * (factor[i] * SIXTH);
		}

//                 for (integer a = 0; a < NDIM; ++a) {
//                     A0(a) = m0() * D(a);
//                     for (integer b = 0; b < NDIM; ++b) {
//                         if (type != RHO) {
//                             A0(a) -= m0(a) * D(a, b);
//                         }
//                         for (integer c = b; c < NDIM; ++c) {
//                             A0(a) += m0(c, b) * D(a, b, c) * (factor(b, c) * HALF);
//                         }
//                     }
//                 }
		for (integer a = 0; a < NDIM; ++a) {
			int const *ab_idx_map = to_ab_idx_map3[a];
			int const *abc_idx_map = to_abc_idx_map3[a];

			A0(a) = m0() * D(a);
			for (integer i = 0; i != 6; ++i) {
				if (type != RHO && i < 3) {
					A0(a) -= m0(a) * D[ab_idx_map[i]];
				}
				const integer cb_idx = cb_idx_map[i];
				A0(a) += m0[cb_idx] * D[abc_idx_map[i]] * (factor[cb_idx] * HALF);
			}
		}

		if (type == RHO) {
//                     for (integer a = 0; a < NDIM; ++a) {
//                         for (integer b = 0; b < NDIM; ++b) {
//                             for (integer c = b; c < NDIM; ++c) {
//                                 for (integer d = c; d < NDIM; ++d) {
//                                     const auto tmp = D(a, b, c, d) * (factor(b, c, d) * SIXTH);
//                                     B0[a] -= n0(b, c, d) * tmp;
//                                 }
//                             }
//                         }
//                     }
			for (integer a = 0; a < NDIM; ++a) {
				int const *abcd_idx_map = to_abcd_idx_map3[a];
				for (integer i = 0; i != 10; ++i) {
					const integer bcd_idx = bcd_idx_map[i];
					const auto tmp = D[abcd_idx_map[i]] * (factor[bcd_idx] * SIXTH);
					BB0[a] -= n0[bcd_idx] * tmp;
				}
			}
		}

#ifdef OCTOTIGER_HAVE_GRAV_PAR
                std::lock_guard<hpx::spinlock> lock(*L_mtx);
#endif
			for (integer i = 0; i != simd_len && i + li < list_size; ++i) {
				const integer iii0 = bnd.first[li + i];
#pragma GCC ivdep
				for (integer j = 0; j != 4; ++j) {
					L(j, iii0) += A0[j][i];
				}
				if (type == RHO) {
#pragma GCC ivdep
					for (integer j = 0; j != NDIM; ++j) {
						L_c(j, iii0) += BB0[j][i];
					}
				}
			}
		}
	});

}

void grid::compute_boundary_interactions_monopole_multipole(gsolve_type type, const std::vector<boundary_interaction_type> &ilist_n_bnd,
		const gravity_boundary_type &mpoles) {
	PROFILE();

	auto &M = *M_ptr;
	auto &mon = *mon_ptr;

	std::array<real, NDIM> Xbase = { X[0][hindex(H_BW, H_BW, H_BW)], X[1][hindex(H_BW, H_BW, H_BW)], X[2][hindex(H_BW, H_BW, H_BW)] };

	const auto &com0 = *com_ptr[0];
	hpx::experimental::for_loop(for_loop_policy, 0, ilist_n_bnd.size(), [&mpoles, &Xbase, &com0, &ilist_n_bnd, type, this, &M](std::size_t si) {
		taylor<4, simd_vector> n0;
		std::array<simd_vector, NDIM> dX;
		std::array<simd_vector, NDIM> X;
		std::array<simd_vector, NDIM> Y;

		boundary_interaction_type const &bnd = ilist_n_bnd[si];
		integer index = (mpoles.local_semaphore != nullptr) ? bnd.second : si;
		const integer list_size = bnd.first.size();

#pragma GCC ivdep
		for (integer d = 0; d != NDIM; ++d) {
			Y[d] = bnd.x[d] * dx + Xbase[d];
		}

		simd_vector m0 = (*(mpoles.m))[index];
		for (integer li = 0; li < list_size; li += simd_len) {
			for (integer i = 0; i != simd_len && li + i < list_size; ++i) {
				const integer iii0 = bnd.first[li + i];

#pragma GCC ivdep
		for (integer d = 0; d < NDIM; ++d) {
			X[d][i] = com0(d, iii0);
		}
		if (type == RHO) {

			real const tmp = m0[i] / M(0, iii0);
#pragma GCC ivdep
		for (integer j = taylor_sizes[2]; j != taylor_sizes[3]; ++j) {
			n0[j][i] = -M(j, iii0) * tmp;
		}
	}
}

if (type != RHO) {
#pragma GCC ivdep
		for (integer j = taylor_sizes[2]; j != taylor_sizes[3]; ++j) {
			n0[j] = ZERO;
		}
	}
#pragma GCC ivdep
		for (integer d = 0; d < NDIM; ++d) {
			dX[d] = X[d] - Y[d];
		}

		taylor<5, simd_vector> D;
		taylor<4, simd_vector> A0;
		std::array<simd_vector, NDIM> BB0 = { simd_vector(0.0), simd_vector(0.0), simd_vector(0.0) };

		D.set_basis(dX);

		A0[0] = m0 * D[0];
		for (integer i = taylor_sizes[0]; i != taylor_sizes[2]; ++i) {
			A0[i] = m0 * D[i];
		}
		for (integer i = taylor_sizes[2]; i != taylor_sizes[3]; ++i) {
			A0[i] = m0 * D[i];
		}

		if (type == RHO) {
//                     for (integer a = 0; a != NDIM; ++a) {
//                         for (integer b = 0; b != NDIM; ++b) {
//                             for (integer c = b; c != NDIM; ++c) {
//                                 for (integer d = c; d != NDIM; ++d) {
//                                     const auto tmp = D(a, b, c, d) * (factor(b, c, d) * SIXTH);
//                                     B0[a] -= n0(b, c, d) * tmp;
//                                 }
//                             }
//                         }
//                     }
			for (integer a = 0; a != NDIM; ++a) {
				int const *abcd_idx_map = to_abcd_idx_map3[a];
				for (integer i = 0; i != 10; ++i) {
					const integer bcd_idx = bcd_idx_map[i];
					const auto tmp = D[abcd_idx_map[i]] * (factor[bcd_idx] * SIXTH);
					BB0[a] -= n0[bcd_idx] * tmp;
				}
			}
		}

#ifdef OCTOTIGER_HAVE_GRAV_PAR
                std::lock_guard<hpx::spinlock> lock(*L_mtx);
#endif
			for (integer i = 0; i != simd_len && i + li < list_size; ++i) {
				const integer iii0 = bnd.first[li + i];
#pragma GCC ivdep
				for (integer j = 0; j != taylor_sizes[3]; ++j) {
					L(j, iii0) += A0[j][i];
				}
				if (type == RHO) {
#pragma GCC ivdep
					for (integer j = 0; j != NDIM; ++j) {
						L_c(j, iii0) += BB0[j][i];
					}
				}
			}
		}
	});

}

void grid::compute_boundary_interactions_monopole_monopole(gsolve_type type, const std::vector<boundary_interaction_type> &ilist_n_bnd,
		const gravity_boundary_type &mpoles) {
	PROFILE();

	auto &M = *M_ptr;
	auto &mon = *mon_ptr;

	// Coefficients for potential evaluation? (David)
	alignas(64) double di0[8] = { 1. / dx, 1. / sqr(dx), 1. / sqr(dx), 1. / sqr(dx) };
	const v4sd d0(di0, Vc::Aligned);

	hpx::experimental::for_loop(for_loop_policy, 0, ilist_n_bnd.size(), [&mpoles, &ilist_n_bnd, &d0, this](std::size_t si) {

		boundary_interaction_type const &bnd = ilist_n_bnd[si];
		const integer dsize = bnd.first.size();
		integer index = (mpoles.local_semaphore != nullptr) ? bnd.second : si;
		v4sd m0 = (*(mpoles).m)[index];
		m0 *= d0;

		for (integer li = 0; li < dsize; ++li) {
			const integer iii0 = bnd.first[li];
#if defined(OCTOTIGER_LEGACY_VC)
            auto tmp1 = m0 * bnd.four[li];
#else
            v4sd four{bnd.four[li][0], bnd.four[li][1], bnd.four[li][2], bnd.four[li][3]};
			auto tmp1 = m0 * four;
#endif

			for (integer i = 0; i != 4; ++i) {
				L(i, iii0) += tmp1[i];
			}
		}
	});

}

void compute_ilist() {
	std::cout << "Starting to compute ilist..." << std::endl;
	// factor = 0.0;
	// factor() += 1.0;
	// for (integer a = 0; a < NDIM; ++a) {
	//     factor(a) += 1.0;
	//     for (integer b = 0; b < NDIM; ++b) {
	//         factor(a, b) += 1.0;
	//         for (integer c = 0; c < NDIM; ++c) {
	//             factor(a, b, c) += 1.0;
	//         }
	//     }
	// }

	const integer inx = INX;
	const integer nx = inx;
	interaction_type np;
	interaction_type dp;
	std::vector<interaction_type> ilist_r0;
	std::vector<interaction_type> ilist_n0;
	std::vector<interaction_type> ilist_d0;
	std::array<std::vector<interaction_type>, geo::direction::count()> ilist_n0_bnd;
	std::array<std::vector<interaction_type>, geo::direction::count()> ilist_d0_bnd;
	const real theta0 = opts().theta;
	const auto theta = [](integer i0, integer j0, integer k0, integer i1, integer j1, integer k1) {
		real tmp = (sqr(i0 - i1) + sqr(j0 - j1) + sqr(k0 - k1));
		// protect against sqrt(0)
		if (tmp > 0.0) {
			return 1.0 / (std::sqrt(tmp));
		} else {
			return 1.0e+10;
		}
	};
	const auto interior = [](integer i, integer j, integer k) {
		bool rc = true;
		if (i < 0 || i >= G_NX) {
			rc = false;
		} else if (j < 0 || j >= G_NX) {
			rc = false;
		} else if (k < 0 || k >= G_NX) {
			rc = false;
		}
		return rc;
	};
	const auto neighbor_dir = [](integer i, integer j, integer k) {
		integer i0 = 0, j0 = 0, k0 = 0;
		if (i < 0) {
			i0 = -1;
		} else if (i >= G_NX) {
			i0 = +1;
		}
		if (j < 0) {
			j0 = -1;
		} else if (j >= G_NX) {
			j0 = +1;
		}
		if (k < 0) {
			k0 = -1;
		} else if (k >= G_NX) {
			k0 = +1;
		}
		geo::direction d;
		d.set(i0, j0, k0);
		return d;
	};
	integer max_d = 0;
	integer width = INX;
	for (integer i0 = 0; i0 != nx; ++i0) {
		for (integer j0 = 0; j0 != nx; ++j0) {
			for (integer k0 = 0; k0 != nx; ++k0) {
				integer this_d = 0;
				integer ilb = std::min(i0 - width, integer(0));
				integer jlb = std::min(j0 - width, integer(0));
				integer klb = std::min(k0 - width, integer(0));
				integer iub = std::max(i0 + width + 1, G_NX);
				integer jub = std::max(j0 + width + 1, G_NX);
				integer kub = std::max(k0 + width + 1, G_NX);
				for (integer i1 = ilb; i1 < iub; ++i1) {
					for (integer j1 = jlb; j1 < jub; ++j1) {
						for (integer k1 = klb; k1 < kub; ++k1) {
							const real x = i0 - i1;
							const real y = j0 - j1;
							const real z = k0 - k1;
							// protect against sqrt(0)
							const real tmp = sqr(x) + sqr(y) + sqr(z);
							const real r = (tmp == 0) ? 0 : std::sqrt(tmp);
							const real r3 = r * r * r;
#if defined(OCTOTIGER_LEGACY_VC)
                            v4sd four;
#else
							std::array<real, 4> four;
#endif
							if (r > 0.0) {
								four[0] = -1.0 / r;
								four[1] = x / r3;
								four[2] = y / r3;
								four[3] = z / r3;
							} else {
								for (integer i = 0; i != 4; ++i) {
									four[i] = 0.0;
								}
							}
							if (i0 == i1 && j0 == j1 && k0 == k1) {
								continue;
							}
							const integer i0_c = (i0 + INX) / 2 - INX / 2;
							const integer j0_c = (j0 + INX) / 2 - INX / 2;
							const integer k0_c = (k0 + INX) / 2 - INX / 2;
							const integer i1_c = (i1 + INX) / 2 - INX / 2;
							const integer j1_c = (j1 + INX) / 2 - INX / 2;
							const integer k1_c = (k1 + INX) / 2 - INX / 2;
							const real theta_f = theta(i0, j0, k0, i1, j1, k1);
							const real theta_c = theta(i0_c, j0_c, k0_c, i1_c, j1_c, k1_c);
							const integer iii0 = gindex(i0, j0, k0);
							const integer iii1n = gindex((i1 + INX) % INX, (j1 + INX) % INX, (k1 + INX) % INX);
							const integer iii1 = gindex(i1, j1, k1);
							if (theta_c > theta0 && theta_f <= theta0) {
								np.first = iii0;
								np.second = iii1n;
								np.four = four;
								np.x[XDIM] = i1;
								np.x[YDIM] = j1;
								np.x[ZDIM] = k1;
								if (interior(i1, j1, k1) && interior(i0, j0, k0)) {
									if (iii1 > iii0) {
										ilist_n0.push_back(np);
									}
								} else if (interior(i0, j0, k0)) {
									ilist_n0_bnd[neighbor_dir(i1, j1, k1)].push_back(np);
								}
							}
							if (theta_c > theta0) {
								++this_d;
								dp.first = iii0;
								dp.second = iii1n;
								dp.x[XDIM] = i1;
								dp.x[YDIM] = j1;
								dp.x[ZDIM] = k1;
								dp.four = four;
								if (interior(i1, j1, k1) && interior(i0, j0, k0)) {
									if (iii1 > iii0) {
										ilist_d0.push_back(dp);
									}
								} else if (interior(i0, j0, k0)) {
									ilist_d0_bnd[neighbor_dir(i1, j1, k1)].push_back(dp);
								}
							}
							if (theta_f <= theta0) {
								np.first = iii0;
								np.second = iii1n;
								np.x[XDIM] = i1;
								np.x[YDIM] = j1;
								np.x[ZDIM] = k1;
								np.four = four;
								if (interior(i1, j1, k1) && interior(i0, j0, k0)) {
									if (iii1 > iii0) {
										ilist_r0.push_back(np);
									}
								}
							}
						}
					}
				}
				max_d = std::max(max_d, this_d);
			}
		}
	}

//     printf("# direct = %i\n", int(max_d));
	ilist_n = std::vector<interaction_type>(ilist_n0.begin(), ilist_n0.end());
	ilist_d = std::vector<interaction_type>(ilist_d0.begin(), ilist_d0.end());
	ilist_r = std::vector<interaction_type>(ilist_r0.begin(), ilist_r0.end());
	for (auto &dir : geo::direction::full_set()) {
		auto &d = ilist_d_bnd[dir];
		auto &d0 = ilist_d0_bnd[dir];
		auto &n = ilist_n_bnd[dir];
		auto &n0 = ilist_n0_bnd[dir];
		for (auto i0 : d0) {
			bool found = false;
			for (auto &i : d) {
				if (i.second == i0.second) {
					i.first.push_back(i0.first);
					i.four.push_back(i0.four);
					found = true;
					break;
				}
			}
			if (!found) {
				boundary_interaction_type i;
				i.second = i0.second;
				i.x = i0.x;
				n.push_back(i);
				i.first.push_back(i0.first);
				i.four.push_back(i0.four);
				d.push_back(i);
			}
		}
		for (auto i0 : n0) {
			bool found = false;
			for (auto &i : n) {
				if (i.second == i0.second) {
					i.first.push_back(i0.first);
					i.four.push_back(i0.four);
					found = true;
					break;
				}
			}
			assert(found);
		}
	}
	std::cout << "ilist initialized!" << std::endl;
}

expansion_pass_type grid::compute_expansions(gsolve_type type, const expansion_pass_type *parent_expansions) {
	compute_expansions_in_place(type, parent_expansions);
	expansion_pass_type result;
	if (!is_leaf) {
		result.first = L;
		if (opts().fmm_expansion_degree >= 4) result.higher = L_higher;
		if (type == RHO) {
			result.second = L_c;
		}
	}
	return result;
}

namespace {
constexpr integer fmm_child_offset(integer child) {
	return gindex(child & 1, (child >> 1) & 1, (child >> 2) & 1);
}

real sum_lanes(const simd_vector &values) {
#if !defined(HPX_HAVE_DATAPAR_VC) || (defined(Vc_IS_VERSION_1) && Vc_IS_VERSION_1)
	return values.sum();
#else
	return Vc::reduce(values);
#endif
}
} // namespace

void grid::compute_expansions_in_place(gsolve_type type, const expansion_pass_type *parent_expansions) {
	PROFILE();

	if (!is_root) {
		constexpr integer parent_width = INX / 2;
		const auto &centers = *com_ptr[0];
		const auto &parent_centers = *com_ptr[1];
		for (integer i = 0; i != parent_width; ++i) {
			for (integer j = 0; j != parent_width; ++j) {
				for (integer k = 0; k != parent_width; ++k) {
					const integer parent = (i * parent_width + j) * parent_width + k;
					const integer first_child = gindex(2 * i, 2 * j, 2 * k);
					std::array<simd_vector, NDIM> displacement;
					for (integer d = 0; d != NDIM; ++d) {
						for (integer child = 0; child != NCHILD; ++child) {
							displacement[d][child] = centers(d, first_child + fmm_child_offset(child));
						}
						displacement[d] -= parent_centers(d, parent);
					}

					taylor<4, simd_vector> expansion;
					for (integer c = 0; c != expansion.size(); ++c) {
						expansion[c] = parent_expansions->first(c, parent);
					}
					expansion <<= displacement;
					if (opts().fmm_expansion_degree >= 4) {
						auto shift = [&](auto degree) {
							constexpr int p = decltype(degree)::value;
							constexpr int extra = (p+1)*(p+1)-16;
							simd_vector higher[extra];
							for (int c = 0; c < extra; ++c) higher[c] = parent_expansions->higher(c, parent);
							quartic::translate_local<p>(expansion.ptr(), higher, displacement[0],
								displacement[1], displacement[2], is_leaf ? nullptr : higher);
							if (!is_leaf)
								for (int c = 0; c < extra; ++c)
									for (int ch = 0; ch < NCHILD; ++ch)
										L_higher(c, first_child + fmm_child_offset(ch)) += higher[c][ch];
						};
						if (opts().fmm_expansion_degree == 5) shift(std::integral_constant<int,5>{});
						else shift(std::integral_constant<int,4>{});
					}
					for (integer c = 0; c != expansion.size(); ++c) {
						for (integer child = 0; child != NCHILD; ++child) {
							L(c, first_child + fmm_child_offset(child)) += expansion[c][child];
						}
					}
					if (type == RHO) {
						for (integer d = 0; d != NDIM; ++d) {
							const real correction = parent_expansions->second(d, parent);
							for (integer child = 0; child != NCHILD; ++child) {
								L_c(d, first_child + fmm_child_offset(child)) += correction;
							}
						}
					}
				}
			}
		}
	}

	if (is_leaf) {
		for (integer i = 0; i != G_NX; ++i) {
			for (integer j = 0; j != G_NX; ++j) {
				for (integer k = 0; k != G_NX; ++k) {
					const integer iii = gindex(i, j, k);
					const integer iii0 = h0index(i, j, k);
					const integer iiih = hindex(i + H_BW, j + H_BW, k + H_BW);
					if (type == RHO) {
						G[iii][phi_i] = physcon().G * L(0, iii);
						for (integer d = 0; d < NDIM; ++d) {
							G[iii][gx_i + d] = -physcon().G * L(expansion::index(d), iii);
							if (opts().correct_am_grav) {
								G[iii][gx_i + d] -= physcon().G * L_c(d, iii);
							}
						}
						U[pot_i][iiih] = G[iii][phi_i] * U[rho_i][iiih];
					} else {
						dphi_dt[iii0] = physcon().G * L(0, iii);
					}
				}
			}
		}
	}
}

multipole_pass_type grid::compute_multipoles(gsolve_type type, const multipole_pass_type *child_poles) {
	return compute_multipoles(type, child_poles ? multipole_pass_type(*child_poles) : multipole_pass_type{});
}

multipole_pass_type grid::compute_multipoles(gsolve_type type, multipole_pass_type &&child_poles) {
	PROFILE();

	// The incoming octants have already been assembled in grid-cell order.
	if (!M_ptr || M_ptr.use_count() != 1) {
		M_ptr = std::make_shared<multipole_field>(std::move(child_poles.first));
	} else {
		*M_ptr = std::move(child_poles.first);
	}
	if (!mon_ptr || mon_ptr.use_count() != 1 || (!is_leaf && mon_ptr->capacity() != 0)) {
		mon_ptr = std::make_shared<std::vector<real>>();
	}
	auto &mon = *mon_ptr;
	if (is_leaf) {
		mon.clear();
		mon.reserve(G_N3);
		const real volume = dx * dx * dx;
		for (integer i = 0; i != INX; ++i) {
			for (integer j = 0; j != INX; ++j) {
				for (integer k = 0; k != INX; ++k) {
					const real density = type == RHO ? U[rho_i][hindex(i + H_BW, j + H_BW, k + H_BW)]
						: dUdt[rho_i][h0index(i, j, k)];
					mon.push_back(density * volume);
				}
			}
		}
	} else {
		assert(M_ptr->size() == G_N3);
	}
	if (type == RHO) {
		if (is_leaf) {
			if (!com_ptr[0] || com_ptr[0].use_count() != 1) {
				com_ptr[0] = std::make_shared<fmm_field<NDIM>>();
			}
			auto &centers = *com_ptr[0];
			centers.resize(G_N3);
			const integer first = hindex(H_BW, H_BW, H_BW);
			for (integer i = 0; i != INX; ++i) {
				for (integer j = 0; j != INX; ++j) {
					for (integer k = 0; k != INX; ++k) {
						const integer cell = gindex(i, j, k);
						centers(0, cell) = X[0][first] + i * dx;
						centers(1, cell) = X[1][first] + j * dx;
						centers(2, cell) = X[2][first] + k * dx;
					}
				}
			}
		} else {
			com_ptr[0] = std::make_shared<fmm_field<NDIM>>(std::move(child_poles.second));
		}
	}
	if (!com_ptr[0]) {
		printf("Failed to call RHO before DRHODT\n");
		abort();
	}
	multipole_pass_type result;
	if (is_root) {
		return result;
	}

	constexpr integer parent_width = INX / 2;
	constexpr integer parent_cells = G_N3 / NCHILD;
	const bool compact = opts().gravity_stf;
	result.first.resize(parent_cells, opts().fmm_source_components());
	if (type == RHO) {
		result.second.resize(parent_cells);
		if (!com_ptr[1]) {
			com_ptr[1] = std::make_shared<fmm_field<NDIM>>(parent_cells);
		}
	}
	const auto &centers = *com_ptr[0];
	auto &parent_centers = *com_ptr[1];
	const auto &moments = *M_ptr;
	for (integer i = 0; i != parent_width; ++i) {
		for (integer j = 0; j != parent_width; ++j) {
			for (integer k = 0; k != parent_width; ++k) {
				const integer parent = (i * parent_width + j) * parent_width + k;
				const integer first_child = gindex(2 * i, 2 * j, 2 * k);
				simd_vector child_mass;
				for (integer child = 0; child != NCHILD; ++child) {
					const auto cell = first_child + fmm_child_offset(child);
					child_mass[child] = is_leaf ? mon[cell] : moments(0, cell);
				}
				auto load_higher_moments = [&](auto& coefficients) {
					for (std::size_t c = 1; c != coefficients.size(); ++c) {
						for (integer child = 0; child != NCHILD; ++child) {
							coefficients[c][child] = moments(c, first_child + fmm_child_offset(child));
						}
					}
				};
				auto save_moments = [&](const auto& coefficients) {
					for (std::size_t c = 0; c != coefficients.size(); ++c) {
						result.first(c, parent) = sum_lanes(coefficients[c]);
					}
				};
				std::array<simd_vector, NDIM> displacement;
				const real mass = type == RHO ? sum_lanes(child_mass) : ZERO;
				for (integer d = 0; d != NDIM; ++d) {
					for (integer child = 0; child != NCHILD; ++child) {
						displacement[d][child] = centers(d, first_child + fmm_child_offset(child));
					}
					if (type == RHO) {
						parent_centers(d, parent) = sum_lanes(displacement[d] * child_mass) / mass;
						result.second(d, parent) = parent_centers(d, parent);
					}
					displacement[d] -= parent_centers(d, parent);
				}

				if (opts().fmm_expansion_degree >= 4) {
					auto translate = [&](auto degree) {
						const int base = compact ? 16 : 20;
						constexpr int p = decltype(degree)::value;
						constexpr int extra = (p+1)*(p+1)-16;
						simd_vector higher[extra];
						if (is_leaf) {
							quartic::translate_source<p,true>(higher, &child_mass,
								displacement[0], displacement[1], displacement[2]);
						} else {
							simd_vector child_coeff[16+extra];
							quartic::pack_lower(child_coeff, [&](int c) {
								simd_vector value;
								for (int ch = 0; ch < NCHILD; ++ch)
									value[ch] = multipole_component(moments, c, first_child + fmm_child_offset(ch));
								return value;
							});
							for (int c = 0; c < extra; ++c)
								for (int ch = 0; ch < NCHILD; ++ch)
									child_coeff[16+c][ch] = moments(base+c, first_child + fmm_child_offset(ch));
							quartic::translate_source<p,false>(higher, child_coeff,
								displacement[0], displacement[1], displacement[2]);
						}
						for (int c = 0; c < extra; ++c) result.first(base+c, parent) = sum_lanes(higher[c]);
					};
					if (opts().fmm_expansion_degree == 5) translate(std::integral_constant<int,5>{});
					else translate(std::integral_constant<int,4>{});
				}

				if (compact) {
					std::array<simd_vector, stf::component_count> child_moments;
					child_moments[0] = child_mass;
					if (is_leaf) {
						stf::translate_point(child_moments, displacement);
					} else {
						load_higher_moments(child_moments);
						stf::translate_moments(child_moments, displacement);
					}
					save_moments(child_moments);
				} else {
					taylor<4, simd_vector> child_moments;
					child_moments[0] = child_mass;
					if (is_leaf) {
						for (integer c = 1; c != child_moments.size(); ++c) child_moments[c] = ZERO;
					} else {
						load_higher_moments(child_moments);
					}
					child_moments >>= displacement;
					save_moments(child_moments);
				}
			}
		}
	}
	return result;
}

gravity_boundary_type grid::get_gravity_boundary(const geo::direction &dir, bool is_local) {
	PROFILE();

	gravity_boundary_type data;
	if (is_local) {
		if (is_leaf) {
			data.m = mon_ptr;
		} else {
			data.M = M_ptr;
			data.x = com_ptr[0];
		}
	} else {
		data.allocate(is_leaf);
		const auto &list = ilist_n_bnd[dir.flip()];
		if (is_leaf) {
			data.m->reserve(list.size());
			for (const auto &entry : list) {
				data.m->push_back((*mon_ptr)[entry.second]);
			}
		} else {
			data.M->resize(list.size(), M_ptr->components());
			data.x->resize(list.size());
			for (std::size_t c = 0; c < M_ptr->components(); ++c) {
				for (std::size_t i = 0; i != list.size(); ++i) {
					(*data.M)(c, i) = (*M_ptr)(c, list[i].second);
				}
			}
			for (integer d = 0; d != NDIM; ++d) {
				for (std::size_t i = 0; i != list.size(); ++i) {
					(*data.x)(d, i) = (*com_ptr[0])(d, list[i].second);
				}
			}
		}
	}

	return data;
}

neighbor_gravity_type grid::fill_received_array(neighbor_gravity_type raw_input) {
	PROFILE();
	const std::vector<boundary_interaction_type> &list = ilist_n_bnd[raw_input.direction];
	neighbor_gravity_type filled_array;
	filled_array.data.allocate(raw_input.is_monopole);
	constexpr size_t blocksize = INX * INX * INX;
	filled_array.direction = raw_input.direction;
	filled_array.is_monopole = raw_input.is_monopole;
	if (raw_input.is_monopole) {
		// fill with unimportant data
		filled_array.data.m->resize(blocksize);
		// Overwrite data that matters
		int counter = 0;
		for (const auto &i : list) {
			const integer iii = i.second;
			filled_array.data.m->at(iii) = raw_input.data.m->at(counter);
			counter++;
		}
	} else {
		filled_array.data.M->resize(blocksize, raw_input.data.M->components());
		filled_array.data.x->resize(blocksize);
		// A consumer of the expanded block may visit cells absent from the packet.
		filled_array.data.M->fill(0.0);
		filled_array.data.x->fill(0.0);
		for (std::size_t c = 0; c < raw_input.data.M->components(); ++c) {
			for (std::size_t i = 0; i != list.size(); ++i) {
				(*filled_array.data.M)(c, list[i].second) = (*raw_input.data.M)(c, i);
			}
		}
		for (integer d = 0; d != NDIM; ++d) {
			for (std::size_t i = 0; i != list.size(); ++i) {
				(*filled_array.data.x)(d, list[i].second) = (*raw_input.data.x)(d, i);
			}
		}
	}
	return filled_array;
}

const std::vector<boundary_interaction_type>& grid::get_ilist_n_bnd(const geo::direction &dir) {
	return ilist_n_bnd[dir];
}

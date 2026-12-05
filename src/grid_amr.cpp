//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "octotiger/grid.hpp"
#include "octotiger/test_problems/amr/amr.hpp"
#include "octotiger/unitiger/util.hpp"

std::vector<real> grid::get_subset(const std::array<integer, NDIM> &lb, const std::array<integer, NDIM> &ub, bool energy_only) {
	PROFILE();
	std::vector<real> data;
	for (int f = 0; f < opts().n_fields; f++) {
		if (!energy_only || f == egas_i) {
			for (int i = lb[0]; i < ub[0]; i++) {
				for (int j = lb[1]; j < ub[1]; j++) {
					for (int k = lb[2]; k < ub[2]; k++) {
						data.push_back(U[f][hindex(i, j, k)]);
					}
				}
			}
		}
	}
	return std::move(data);
}

void grid::set_hydro_amr_boundary(const std::vector<real> &data, const geo::direction &dir, bool energy_only) {
	PROFILE();

	std::array<integer, NDIM> lb, ub;
	int l = 0;
	get_boundary_size(lb, ub, dir, OUTER, INX / 2, H_BW);
	for (int i = lb[0]; i < ub[0]; i++) {
		for (int j = lb[1]; j < ub[1]; j++) {
			for (int k = lb[2]; k < ub[2]; k++) {
				is_coarse[hSindex(i, j, k)]++;
				assert(i < H_BW || i >= HS_NX - H_BW || j < H_BW || j >= HS_NX - H_BW || k < H_BW || k >= HS_NX - H_BW);
			}
		}
	}

	for (int dim = 0; dim < NDIM; dim++) {
		lb[dim] = std::max(lb[dim] - 1, integer(0));
		ub[dim] = std::min(ub[dim] + 1, integer(HS_NX));
	}

	for (int f = 0; f < opts().n_fields; f++) {
		if (!energy_only || f == egas_i) {
			for (int i = lb[0]; i < ub[0]; i++) {
				for (int j = lb[1]; j < ub[1]; j++) {
					for (int k = lb[2]; k < ub[2]; k++) {
						has_coarse[hSindex(i, j, k)]++;
						Ushad[f][hSindex(i, j, k)] = data[l++];
					}
				}
			}
		}
	}
	assert(l == data.size());
}

void grid::complete_hydro_amr_boundary(bool energy_only) {
	PROFILE();

	const auto limiter = [](double a, double b) {
		return minmod_theta(a, b, 64./37.);
	};
	const int first_field = energy_only ? egas_i : 0;
	const int end_field = energy_only ? egas_i + 1 : opts().n_fields;
	for (int f = first_field; f < end_field; ++f) {
		const auto& uc = Ushad[f];
		for (int i = 0; i < H_NX; ++i) {
			const int i0 = (i + H_BW) / 2;
			const int is = (i + H_BW) % 2 ? 1 : -1;
			for (int j = 0; j < H_NX; ++j) {
				const int j0 = (j + H_BW) / 2;
				const int js = (j + H_BW) % 2 ? 1 : -1;
				for (int k = 0; k < H_NX; ++k) {
					const int k0 = (k + H_BW) / 2;
					const int iii0 = hSindex(i0, j0, k0);
					if (!is_coarse[iii0]) continue;
					const int ks = (k + H_BW) % 2 ? 1 : -1;
					const auto u0 = uc[iii0];
					const auto s_x = limiter(uc[iii0 + is * HS_DNX] - u0, u0 - uc[iii0 - is * HS_DNX]);
					const auto s_y = limiter(uc[iii0 + js * HS_DNY] - u0, u0 - uc[iii0 - js * HS_DNY]);
					const auto s_z = limiter(uc[iii0 + ks * HS_DNZ] - u0, u0 - uc[iii0 - ks * HS_DNZ]);
					const auto s_xy = limiter(uc[iii0 + is * HS_DNX + js * HS_DNY] - u0, u0 - uc[iii0 - is * HS_DNX - js * HS_DNY]);
					const auto s_xz = limiter(uc[iii0 + is * HS_DNX + ks * HS_DNZ] - u0, u0 - uc[iii0 - is * HS_DNX - ks * HS_DNZ]);
					const auto s_yz = limiter(uc[iii0 + js * HS_DNY + ks * HS_DNZ] - u0, u0 - uc[iii0 - js * HS_DNY - ks * HS_DNZ]);
					const auto s_xyz = limiter(uc[iii0 + is * HS_DNX + js * HS_DNY + ks * HS_DNZ] - u0,
							u0 - uc[iii0 - is * HS_DNX - js * HS_DNY - ks * HS_DNZ]);
					double uf = u0;
					uf += (9.0 / 64.0) * (s_x + s_y + s_z);
					uf += (3.0 / 64.0) * (s_xy + s_yz + s_xz);
					uf += (1.0 / 64.0) * s_xyz;
					U[f][hindex(i, j, k)] = uf;
				}
			}
		}
	}
}

std::pair<real, real> grid::amr_error() const {

	const auto is_physical = [this](int i, int j, int k) {
		const integer iii = hindex(i, j, k);
		const auto x = X[XDIM][iii];
		const auto y = X[YDIM][iii];
		const auto z = X[ZDIM][iii];
		if (std::abs(x) > opts().xscale) {
			return true;
		}
		if (std::abs(y) > opts().xscale) {
			return true;
		}
		if (std::abs(z) > opts().xscale) {
			return true;
		}
		return false;
	};

	real sum = 0.0, V = 0.0;
	const real dV = dx * dx * dx;
	for (int i = 0; i < H_NX; i++) {
		for (int j = 0; j < H_NX; j++) {
			for (int k = 0; k < H_NX; k++) {
				const int iii = hindex(i, j, k);
				const auto x = X[XDIM][iii];
				const auto y = X[YDIM][iii];
				const auto z = X[ZDIM][iii];
				if (!is_physical(i, j, k)) {
					const int i0 = (i + H_BW) / 2;
					const int j0 = (j + H_BW) / 2;
					const int k0 = (k + H_BW) / 2;
					const int iii0 = hSindex(i0, j0, k0);
					if (is_coarse[iii0]) {
						const double v0 = amr_test_analytic(x, y, z);
						const double v1 = U[rho_i][iii];
						sum += std::pow(v0 - v1, 2) * dV;
						FILE *fp = fopen("error.txt", "at");
						fprintf(fp, "%e %e %e\n", double(y), double(v0), double(v1));
						fclose(fp);
						V += dV;
					}
				}
			}
		}
	}
	return std::make_pair(sum, V);
}

void grid::clear_amr() {
	PROFILE();
	std::fill(is_coarse.begin(), is_coarse.end(), 0);
	std::fill(has_coarse.begin(), has_coarse.end(), 0);
}

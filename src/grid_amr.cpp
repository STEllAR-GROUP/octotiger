//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "octotiger/grid.hpp"
#include "octotiger/test_problems/amr/amr.hpp"
#include "octotiger/unitiger/hydro_impl/amr_positivity.hpp"
#include "octotiger/unitiger/util.hpp"

std::vector<real> grid::get_subset(const std::array<integer, NDIM> &lb, const std::array<integer, NDIM> &ub, bool energy_only) {
	PROFILE();
	std::vector<real> data;
	data.reserve((energy_only ? 1 : opts().n_fields) * (ub[0] - lb[0]) * (ub[1] - lb[1]) * (ub[2] - lb[2]));
	const int end = energy_only ? egas_i + 1 : opts().n_fields;
	for (int f = energy_only ? egas_i : 0; f < end; ++f) {
		for (int i = lb[0]; i < ub[0]; ++i) {
			for (int j = lb[1]; j < ub[1]; ++j) {
				const auto row = U[f].begin() + hindex(i, j, lb[2]);
				data.insert(data.end(), row, row + (ub[2] - lb[2]));
			}
		}
	}
	return data;
}

void grid::hydro_amr_bounds(std::array<integer, NDIM> &lb, std::array<integer, NDIM> &ub,
		const geo::direction &dir, bool energy_only, int *centers) {
	// One coarse center produces the two nearest fine ghosts. Include
	// one more cell on each side of the centers for the slope stencil.
	get_boundary_size(lb, ub, dir, OUTER, INX / 2, H_BW, energy_only ? 1 : H_BW);
	if (centers) {
		for (int i = lb[0]; i < ub[0]; ++i) {
			for (int j = lb[1]; j < ub[1]; ++j) {
				std::fill_n(centers + hSindex(i, j, lb[2]), ub[2] - lb[2], 1);
			}
		}
	}
	for (int dim = 0; dim < NDIM; ++dim) {
		lb[dim] = std::max(lb[dim] - 1, integer(0));
		ub[dim] = std::min(ub[dim] + 1, integer(HS_NX));
	}
}

void grid::set_hydro_amr_boundary(const std::vector<real> &data, const geo::direction &dir, bool energy_only) {
	PROFILE();
	std::array<integer, NDIM> lb, ub;
	hydro_amr_bounds(lb, ub, dir, energy_only, is_coarse.data());
	const int end = energy_only ? egas_i + 1 : opts().n_fields;
	std::size_t l = 0;
	for (int f = energy_only ? egas_i : 0; f < end; ++f) {
		for (int i = lb[0]; i < ub[0]; ++i) {
			for (int j = lb[1]; j < ub[1]; ++j) {
				std::copy_n(data.begin() + l, ub[2] - lb[2], Ushad[f].begin() + hSindex(i, j, lb[2]));
				l += ub[2] - lb[2];
			}
		}
	}
	assert(l == data.size());
}

void grid::complete_hydro_amr_boundary(bool energy_only) {
	PROFILE();

	const int nfields = opts().n_fields;
	using oct_array = std::array<std::array<std::array<double, 2>, 2>, 2>;
	static thread_local std::vector<std::vector<oct_array>> Uf(nfields, std::vector<oct_array>(HS_N3));

	std::array<double, NDIM> xmin;
	for (int dim = 0; dim < NDIM; dim++) {
		xmin[dim] = X[dim][0];
	}

	const auto limiter = [](double a, double b) {
		return minmod_theta(a, b, 64./37.);
	};

	for (int f = 0; f < nfields; f++) {
		if (!energy_only || f == egas_i) {

			for (int i0 = 1; i0 < HS_NX - 1; i0++) {
				for (int j0 = 1; j0 < HS_NX - 1; j0++) {
					for (int k0 = 1; k0 < HS_NX - 1; k0++) {
						const int iii0 = hSindex(i0, j0, k0);
						if (is_coarse[iii0]) {
							for (int ir = 0; ir < 2; ir++) {
								for (int jr = 0; jr < 2; jr++) {
									for (int kr = 0; kr < 2; kr++) {
										const auto is = ir % 2 ? +1 : -1;
										const auto js = jr % 2 ? +1 : -1;
										const auto ks = kr % 2 ? +1 : -1;
										const auto &u0 = Ushad[f][iii0];
										const auto &uc = Ushad[f];
										const auto s_x = limiter(uc[iii0 + is * HS_DNX] - u0, u0 - uc[iii0 - is * HS_DNX]);
										const auto s_y = limiter(uc[iii0 + js * HS_DNY] - u0, u0 - uc[iii0 - js * HS_DNY]);
										const auto s_z = limiter(uc[iii0 + ks * HS_DNZ] - u0, u0 - uc[iii0 - ks * HS_DNZ]);
										const auto s_xy = limiter(uc[iii0 + is * HS_DNX + js * HS_DNY] - u0, u0 - uc[iii0 - is * HS_DNX - js * HS_DNY]);
										const auto s_xz = limiter(uc[iii0 + is * HS_DNX + ks * HS_DNZ] - u0, u0 - uc[iii0 - is * HS_DNX - ks * HS_DNZ]);
										const auto s_yz = limiter(uc[iii0 + js * HS_DNY + ks * HS_DNZ] - u0, u0 - uc[iii0 - js * HS_DNY - ks * HS_DNZ]);
										const auto s_xyz = limiter(uc[iii0 + is * HS_DNX + js * HS_DNY + ks * HS_DNZ] - u0,
												u0 - uc[iii0 - is * HS_DNX - js * HS_DNY - ks * HS_DNZ]);
										auto &uf = Uf[f][iii0][ir][jr][kr];
										uf = u0;
										uf += (9.0 / 64.0) * (s_x + s_y + s_z);
										uf += (3.0 / 64.0) * (s_xy + s_yz + s_xz);
										uf += (1.0 / 64.0) * s_xyz;
									}
								}
							}
						}
					}
				}
			}
		}
	}

	if (!energy_only) {
		for (int i0 = 1; i0 < HS_NX - 1; i0++) {
			for (int j0 = 1; j0 < HS_NX - 1; j0++) {
				for (int k0 = 1; k0 < HS_NX - 1; k0++) {
					const int iii0 = hSindex(i0, j0, k0);
					if (is_coarse[iii0]) {
						limit_amr_hydro_pairs<double>(true, nfields,
							[&](int f) { return Ushad[f][iii0]; },
							[&](int f, int o) -> double& { return Uf[f][iii0][o >> 2][(o >> 1) & 1][o & 1]; });

						for (int ir = 0; ir < 2; ir++) {
							for (int jr = 0; jr < 2; jr++) {
								for (int kr = 0; kr < 2; kr++) {
									const auto i1 = 2 * i0 - H_BW + ir;
									const auto j1 = 2 * j0 - H_BW + jr;
									const auto k1 = 2 * k0 - H_BW + kr;
									const auto x = (i1) * dx + xmin[XDIM];
									const auto y = (j1) * dx + xmin[YDIM];
									const auto z = (k1) * dx + xmin[ZDIM];
									Uf[lx_i][iii0][ir][jr][kr] -= y * Uf[sz_i][iii0][ir][jr][kr] - z * Uf[sy_i][iii0][ir][jr][kr];
									Uf[ly_i][iii0][ir][jr][kr] += x * Uf[sz_i][iii0][ir][jr][kr] - z * Uf[sx_i][iii0][ir][jr][kr];
									Uf[lz_i][iii0][ir][jr][kr] -= x * Uf[sy_i][iii0][ir][jr][kr] - y * Uf[sx_i][iii0][ir][jr][kr];
								}
							}
						}
						double zx = 0, zy = 0, zz = 0, rho = 0;
						for (int ir = 0; ir < 2; ir++) {
							for (int jr = 0; jr < 2; jr++) {
								for (int kr = 0; kr < 2; kr++) {
									zx += Uf[lx_i][iii0][ir][jr][kr] / 8.0;
									zy += Uf[ly_i][iii0][ir][jr][kr] / 8.0;
									zz += Uf[lz_i][iii0][ir][jr][kr] / 8.0;
									//			rho += Uf[rho_i][iii0][ir][jr][kr] / 8.0;
								}
							}
						}
						for (int ir = 0; ir < 2; ir++) {
							for (int jr = 0; jr < 2; jr++) {
								for (int kr = 0; kr < 2; kr++) {
									//					const auto factor = Uf[rho_i][iii0][ir][jr][kr] / rho;
									const auto factor = 1.0;
									Uf[lx_i][iii0][ir][jr][kr] = zx * factor;
									Uf[ly_i][iii0][ir][jr][kr] = zy * factor;
									Uf[lz_i][iii0][ir][jr][kr] = zz * factor;
								}
							}
						}
						for (int ir = 0; ir < 2; ir++) {
							for (int jr = 0; jr < 2; jr++) {
								for (int kr = 0; kr < 2; kr++) {
									const auto i1 = 2 * i0 - H_BW + ir;
									const auto j1 = 2 * j0 - H_BW + jr;
									const auto k1 = 2 * k0 - H_BW + kr;
									const auto x = (i1) * dx + xmin[XDIM];
									const auto y = (j1) * dx + xmin[YDIM];
									const auto z = (k1) * dx + xmin[ZDIM];
									Uf[lx_i][iii0][ir][jr][kr] += y * Uf[sz_i][iii0][ir][jr][kr] - z * Uf[sy_i][iii0][ir][jr][kr];
									Uf[ly_i][iii0][ir][jr][kr] -= x * Uf[sz_i][iii0][ir][jr][kr] - z * Uf[sx_i][iii0][ir][jr][kr];
									Uf[lz_i][iii0][ir][jr][kr] += x * Uf[sy_i][iii0][ir][jr][kr] - y * Uf[sx_i][iii0][ir][jr][kr];
								}
							}
						}
					}
				}
			}
		}
	}
	for (int f = 0; f < nfields; f++) {
		if (!energy_only || f == egas_i) {
			for (int i = 0; i < H_NX; i++) {
				for (int j = 0; j < H_NX; j++) {
					for (int k = 0; k < H_NX; k++) {
						const int i0 = (i + H_BW) / 2;
						const int j0 = (j + H_BW) / 2;
						const int k0 = (k + H_BW) / 2;
						const int iii0 = hSindex(i0, j0, k0);
						const int iiir = hindex(i, j, k);
						if (is_coarse[iii0]) {
							int ir, jr, kr;
							if HOST_CONSTEXPR (H_BW % 2 == 0) {
								ir = i % 2;
								jr = j % 2;
								kr = k % 2;
							} else {
								ir = 1 - (i % 2);
								jr = 1 - (j % 2);
								kr = 1 - (k % 2);
							}
							U[f][iiir] = Uf[f][iii0][ir][jr][kr];
						}
					}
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
}

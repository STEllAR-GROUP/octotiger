// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/grid.hpp"
#include "octotiger/unitiger/hydro_impl/flux.hpp"
#include "octotiger/unitiger/hydro_impl/hydro_performance_counters.hpp"
#include "octotiger/unitiger/hydro_impl/staged_reconstruct.hpp"

#if !defined(HPX_COMPUTE_DEVICE_CODE)
#include <algorithm>
#include <array>
#include <cassert>
#include <limits>
#include <memory>
#include <vector>

namespace {
using geometry = cell_geometry<NDIM, INX>;
constexpr int owned = geo::direction::count();
constexpr int stride[] = {H_DNX, H_DNY, H_DNZ};

std::unique_ptr<double[]> fresh_field(std::size_t count) {
	std::unique_ptr<double[]> data(new double[count]);
#ifndef NDEBUG
	std::fill_n(data.get(), count, std::numeric_limits<double>::signaling_NaN());
#endif
	return data;
}

struct source_cell {
	int region;
	int offset;
};

struct incident_face {
	int dim;
	int slot;
	int right_cell;
	bool new_right;
};

struct reconstruction_cell {
	int index;
	unsigned needs = 0;
	unsigned pairs = 0;
	unsigned traces = 0;
	std::array<incident_face, NFACE> faces;
	int count = 0;
};

// One geometry table is shared by every leaf. A face belongs to its right cell
// in F, and its two endpoints together own all nine paired quadrature states.
struct block_geometry {
	std::array<source_cell, H_N3> sources;
	std::array<std::vector<int>, owned> sectors;
	std::vector<reconstruction_cell> centers;

	block_geometry() {
		constexpr auto directions = geometry::direction();
		constexpr auto face_points = geometry::face_pts();
		for (int x = 0; x < H_NX; ++x) {
			for (int y = 0; y < H_NX; ++y) {
				for (int z = 0; z < H_NX; ++z) {
					const int index = hindex(x,y,z);
					const auto side = [](int a) { return int(a >= H_BW+INX) - int(a < H_BW); };
					if (!side(x) && !side(y) && !side(z)) {
						sources[index] = {owned, int(h0index(x-H_BW,y-H_BW,z-H_BW))};
					} else {
						geo::direction dir;
						dir.set(side(x),side(y),side(z));
						sources[index] = {int(dir.flat_index()), -1};
					}
				}
			}
		}
		for (int x = -1; x <= INX; ++x) {
			for (int y = -1; y <= INX; ++y) {
				for (int z = -1; z <= INX; ++z) {
					const std::array<int,3> pos{x,y,z};
					const int index = hindex(x+H_BW,y+H_BW,z+H_BW);
					reconstruction_cell cell{};
					cell.index = index;
					for (int dim = 0; dim < NDIM; ++dim) {
						const auto valid = [](int a) { return a >= 0 && a < INX; };
						if (!valid(pos[(dim+1)%3]) || !valid(pos[(dim+2)%3])) continue;
						for (int upper = 0; upper < 2; ++upper) {
							auto face = pos;
							face[dim] += upper;
							if (face[dim] < 0 || face[dim] > INX) continue;
							cell.faces[cell.count++] = {dim, int(findex(face[0],face[1],face[2])),
								index + upper*stride[dim], upper == 0};
							for (int d : face_points[dim]) {
								if (upper) d = geometry::flip_dim(d,dim);
								cell.pairs |= 1u << std::min(d,geometry::NDIR-1-d);
								cell.traces |= 1u << d;
							}
						}
					}
					if (!cell.count) continue;
					for (int d = 0; d < geometry::NDIR/2; ++d) {
						if (!(cell.pairs & (1u << d))) continue;
						for (int distance = -2; distance <= 2; ++distance) {
							const int i = index + distance * directions[d];
							auto& source = sources[i];
							if (source.region == owned) continue;
							cell.needs |= 1u << source.region;
							if (source.offset < 0) {
								auto& sector = sectors[source.region];
								source.offset = int(sector.size());
								sector.push_back(i);
							}
						}
					}
					centers.push_back(cell);
				}
			}
		}
	}
};

// The derivative fields are dormant until flux correction finishes. Treat their
// storage as chunks of complete primitive rows, then use a small tail for the
// cells left over when the field count does not divide the number of cells.
constexpr int owned_cells = INX * INX * INX;

auto bind_primitive_rows(std::vector<std::vector<safe_real>>& chunks,
        double* tail, int nf) {
	// Keep the normal 8^3 table local. Larger tables can exceed an HPX task stack.
#if OCTOTIGER_GRIDDIM > 8
	std::unique_ptr<double*[]> rows(new double*[owned_cells]);
#else
	std::array<double*, owned_cells> rows;
#endif
	const int rows_per_chunk = owned_cells / nf;
	int cell = 0;
	for (auto& chunk : chunks) {
		for (int i = 0; i < rows_per_chunk; ++i)
			rows[cell++] = chunk.data() + i*nf;
	}
	while (cell < owned_cells) {
		rows[cell++] = tail;
		tail += nf;
	}
	return rows;
}

const block_geometry& block() {
	static const block_geometry result;
	return result;
}
}

struct grid::piecemeal_state {
	std::array<std::unique_ptr<double[]>, owned> ghost;
	std::array<std::unique_ptr<double[]>, NDIM * F_N3> pending;
	std::unique_ptr<double[]> pressure;
	std::unique_ptr<double[]> owned_tail;
	timestep_t timestep{};
	int best_key = 0;
	int phase = 0;
	unsigned ready = 0;
};

void grid::piecemeal_deleter::operator()(piecemeal_state* p) const noexcept { delete p; }

void grid::begin_piecemeal_hydro() {
	assert(!piecemeal);
	configure_hydro_fluxes();
	piecemeal.reset(new piecemeal_state);
	if (opts().cdisc_detect) piecemeal->pressure = fresh_field(H_N3);
	const int nf = opts().n_fields;
	// Seed every active face register from its adjacent owned state. At the
	// upper boundary the last owned cell supplies the seed for the extra face.
	for (int dim = 0; dim < NDIM; ++dim) {
		for (int f = 0; f < nf; ++f) {
			for (int x = 0; x < INX+(dim==0); ++x) {
				for (int y = 0; y < INX+(dim==1); ++y) {
					const auto src = U[f].begin()+hindex(std::min<int>(x,INX-1)+H_BW,
						std::min<int>(y,INX-1)+H_BW,H_BW);
					const auto dst = F[dim][f].begin()+findex(x,y,0);
					std::copy_n(src,INX,dst);
					if (dim==2) dst[INX] = src[INX-1];
				}
			}
		}
	}
	// Keep one primitive source as each of its three F slots becomes a flux.
	const int tail_cells = owned_cells % nf;
	if (tail_cells) piecemeal->owned_tail = fresh_field(tail_cells * nf);
	const auto rows = bind_primitive_rows(dUdt,piecemeal->owned_tail.get(),nf);
	for (int x = 0; x < INX; ++x) {
		for (int y = 0; y < INX; ++y) {
			for (int z = 0; z < INX; ++z) {
				const int cell = hindex(x+H_BW,y+H_BW,z+H_BW);
				const int src = findex(x,y,z), dst = h0index(x,y,z);
				hydro::prepare_reconstruction_cell<INX>(
					[&](int f,int) { return F[0][f][src]; }, X, omega, cell,
					[&](int f) -> double& { return rows[dst][f]; },
					piecemeal->pressure ? piecemeal->pressure.get()+cell : nullptr);
			}
		}
	}
}

void grid::compute_piecemeal_hydro(int phase, unsigned ready_pieces) {
	assert(piecemeal && phase == piecemeal->phase);
	auto& work = *piecemeal;
	const auto& layout = block();
	assert((work.ready & ready_pieces) == work.ready);
	const unsigned newly_ready = ready_pieces & ~work.ready;
	const int nf = opts().n_fields;
	for (int region = 0; region < owned; ++region) {
		if (!(newly_ready & (1u << region))) continue;
		const auto& indices = layout.sectors[region];
		auto& buffer = work.ghost[region];
		buffer = fresh_field(indices.size()*nf);
		for (std::size_t j = 0; j < indices.size(); ++j) {
			const int i = indices[j];
			hydro::prepare_reconstruction_cell<INX>(
				[&](int f,int k) { return U[f][k]; }, X, omega, i,
				[&](int f) -> double& { return buffer[j*nf+f]; },
				work.pressure ? work.pressure.get()+i : nullptr);
		}
	}
	const auto rows = bind_primitive_rows(dUdt,work.owned_tail.get(),nf);
	const auto primitive = [&](int i) -> const double* {
		const auto source = layout.sources[i];
		return source.region == owned ? rows[source.offset]
			: work.ghost[source.region].get() + source.offset*nf;
	};
	const auto pressure = [&](int i) { return work.pressure[i]; };
	const auto dx = X[0][H_DNX]-X[0][0];
	constexpr auto face_points = geometry::face_pts();
	auto traces = fresh_field(geometry::NDIR*nf);
	// Reuse completed faces' buffers during this sweep. Only unfinished
	// interfaces retain a one-sided trace when this HPX task suspends.
	std::vector<std::unique_ptr<double[]>> recycled;
	for (const auto& cell : layout.centers) {
		if ((cell.needs & ~ready_pieces) || (phase && !(cell.needs & newly_ready))) continue;
		for (int d = 0; d < geometry::NDIR/2; ++d) {
			if (!(cell.pairs & (1u << d))) continue;
			hydro::reconstruct_cell_pair<INX>(hydro,cell.index,d,primitive,pressure,X,omega,dx,
				[&](int f) -> double& { return traces[d*nf+f]; },
				[&](int f) -> double& { return traces[(geometry::NDIR-1-d)*nf+f]; }, cell.traces);
		}
		for (int a = 0; a < cell.count; ++a) {
			const auto face = cell.faces[a];
			auto& pending = work.pending[face.dim*F_N3+face.slot];
			if (!pending) {
				if (recycled.empty()) pending = fresh_field(geometry::NFACEDIR*nf);
				else {
					pending = std::move(recycled.back());
					recycled.pop_back();
				}
				for (int fi = 0; fi < geometry::NFACEDIR; ++fi) {
					int d = face_points[face.dim][fi];
					if (!face.new_right) d = geometry::flip_dim(d,face.dim);
					std::copy_n(traces.get()+d*nf,nf,pending.get()+fi*nf);
				}
			} else {
				const auto right = [&](int fi,int d,int f) { return face.new_right ? traces[d*nf+f] : pending[fi*nf+f]; };
				const auto left = [&](int fi,int d,int f) { return face.new_right ? pending[fi*nf+f] : traces[d*nf+f]; };
				auto out = [&](int f) -> double& { return F[face.dim][f][face.slot]; };
				integrate_hydro_face<NDIM,INX,physics<NDIM>>(nf,face.dim,face.right_cell,X,omega,dx,
					right,left,out,work.timestep,work.best_key);
				double mass_flux = 0.0;
				for (int f = spc_i; f < nf; ++f) mass_flux += out(f);
				out(rho_i) = mass_flux;
				recycled.push_back(std::move(pending));
			}
		}
	}
	work.ready = ready_pieces;
	++work.phase;
	if (phase == 3) {
		assert(ready_pieces == (1u << owned)-1);
		assert(std::none_of(work.pending.begin(),work.pending.end(), [](const auto& p) { return bool(p); }));
		for (auto& region : work.ghost) region.reset();
		work.pressure.reset();
		work.owned_tail.reset();
		++octotiger::hydro::hydro_legacy_subgrids_processed;
	}
}

timestep_t grid::finish_piecemeal_hydro() {
	assert(piecemeal && piecemeal->phase == 4);
	auto timestep = std::move(piecemeal->timestep);
	piecemeal.reset();
	return timestep;
}
#endif

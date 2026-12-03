//  Copyright (c) 2026 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <string>
#include <utility>

#include <silo.h>

namespace {

[[noreturn]] void fail(std::string const &message) {
	std::fprintf(stderr, "particle orbit check: %s\n", message.c_str());
	std::exit(1);
}

template<class T>
T read_scalar(DBfile *db, char const *name) {
	T v;
	if (DBReadVar(db, name, &v) != 0) {
		fail(std::string("cannot read ") + name);
	}
	return v;
}

struct particle {
	std::array<double, 3> pos, vel;
	double mass;
	std::string leaf;
	int owner;
	std::array<double, 6> bounds;

	bool leaf_contains(std::array<double, 3> const &point) const {
		for (int d = 0; d < 3; ++d) {
			if (!(point[d] >= bounds[d] && point[d] < bounds[d + 3])) {
				return false;
			}
		}
		return true;
	}

	bool leaf_borders_crossing(bool rising) const {
		double const crossing_x = rising ? 0.65 : 0.45;
		return (bounds[2] == 0.0 || bounds[5] == 0.0) &&
			bounds[0] <= crossing_x && crossing_x < bounds[3] &&
			bounds[1] <= 0.35 && 0.35 < bounds[4];
	}
};

struct snapshot {
	double time;
	long long step;
	std::array<particle, 2> particles;
	std::map<std::string, int> leaves;  // octal octree ID -> HPX locality
};

// Silo multimesh references have the form "X.silo.data/0.silo:/123/quadmesh".
// With one output group per locality, the data file stem is the HPX locality ID.
struct block {
	std::filesystem::path file;
	std::string dir;
	int owner;

	explicit block(std::string const &ref) {
		auto const colon = ref.find(":/");
		auto const slash = ref.rfind('/');
		if (colon == ref.npos || slash <= colon + 2) {
			fail("invalid block reference " + ref);
		}
		file = ref.substr(0, colon);
		dir = ref.substr(colon + 1, slash - colon - 1);
		owner = std::stoi(file.stem().string());
	}
};

snapshot read_snapshot(std::filesystem::path const &name, int localities) {
	DBfile *top = DBOpenReal(name.c_str(), DB_UNKNOWN, DB_READ);
	if (!top) {
		fail("cannot open " + name.string());
	}
	if (read_scalar<long long>(top, "locality_count") != localities ||
			read_scalar<long long>(top, "particle_count") != 2) {
		fail(name.string() + " has the wrong locality or particle count");
	}
	double const cm = read_scalar<double>(top, "code_to_cm");
	double const sec = read_scalar<double>(top, "code_to_s");
	double const gram = read_scalar<double>(top, "code_to_g");
	snapshot state;
	state.time = read_scalar<double>(top, "cgs_time") / sec;
	state.step = read_scalar<long long>(top, "step_count");

	DBmultimesh *points = DBGetMultimesh(top, "pointmesh");
	if (!points) {
		fail("missing particle multimesh");
	}
	for (int b = 0; b < points->nblocks; ++b) {
		block const ref(points->meshnames[b]);
		if (ref.dir.back() != 'p') {
			fail("unexpected particle directory " + ref.dir);
		}
		auto const path = name.parent_path() / ref.file;
		DBfile *db = DBOpenReal(path.c_str(), DB_UNKNOWN, DB_READ);
		if (!db) {
			fail("cannot open " + path.string());
		}
		DBpointmesh *pm = DBGetPointmesh(db, (ref.dir + "/pointmesh").c_str());
		if (!pm || pm->datatype != DB_DOUBLE || pm->ndims != 3 || pm->nels < 1 || pm->nels > 2) {
			fail("invalid particle mesh " + ref.dir);
		}
		auto field = [&](char const *name) {
			auto *v = DBGetPointvar(db, (ref.dir + "/" + name).c_str());
			if (!v || v->datatype != DB_DOUBLE || v->nels != pm->nels) {
				fail(std::string("invalid particle variable ") + name);
			}
			return v;
		};
		auto *ids = field("p_id");
		auto *masses = field("p_mass");
		std::array<DBmeshvar *, 3> velocities = {field("p_vx"), field("p_vy"), field("p_vz")};
		for (int i = 0; i < pm->nels; ++i) {
			double const id = static_cast<double *>(ids->vals[0])[i];
			if (id != 0.0 && id != 1.0) {
				fail("unexpected particle ID");
			}
			auto &p = state.particles[static_cast<int>(id)];
			if (!p.leaf.empty()) {
				fail("duplicate particle ID " + std::to_string(int(id)));
			}
			p.leaf = ref.dir.substr(0, ref.dir.size() - 1);
			p.owner = ref.owner;
			p.mass = static_cast<double *>(masses->vals[0])[i] / gram;
			for (int d = 0; d < 3; ++d) {
				p.pos[d] = static_cast<double *>(pm->coords[d])[i] / cm;
				p.vel[d] = static_cast<double *>(velocities[d]->vals[0])[i] * sec / cm;
			}
		}
		for (auto *v : velocities) DBFreeMeshvar(v);
		DBFreeMeshvar(masses);
		DBFreeMeshvar(ids);
		DBFreePointmesh(pm);
		DBClose(db);
	}
	DBFreeMultimesh(points);

	DBmultimesh *mesh = DBGetMultimesh(top, "quadmesh");
	if (!mesh || !mesh->extents || mesh->extentssize != 6) {
		fail("missing leaf bounds");
	}
	for (int b = 0; b < mesh->nblocks; ++b) {
		block const ref(mesh->meshnames[b]);
		state.leaves.emplace(ref.dir, ref.owner);
		for (auto &p : state.particles) {
			if (p.leaf != ref.dir) {
				continue;
			}
			if (p.owner != ref.owner) {
				fail("particle and owning leaf are in different output groups");
			}
			double const *bounds = mesh->extents + 6 * b;
			for (int d = 0; d < 6; ++d) {
				p.bounds[d] = bounds[d] / cm;
			}
			if (!p.leaf_contains(p.pos)) {
				fail("particle lies outside its owning leaf " + p.leaf);
			}
		}
	}
	for (auto const &p : state.particles) {
		if (state.leaves.count(p.leaf) == 0) fail("particle missing or has no owning leaf");
	}
	DBFreeMultimesh(mesh);
	DBClose(top);
	return state;
}

}  // namespace

int main(int argc, char **argv) {
	bool const regrid = argc > 2 && std::string(argv[2]) == "--regrid";
	int const first = regrid ? 3 : 2;
	if (argc < first + 2 || (std::string(argv[1]) != "1" && std::string(argv[1]) != "2")) {
		std::fprintf(stderr, "usage: particle_orbit_check <1|2 localities> [--regrid] "
			"initial.silo [samples ...] final.silo\n");
		return 2;
	}
	int const localities = std::atoi(argv[1]);
	snapshot previous;
	std::array<bool, 2> entered_fine{}, entered_coarse{};
	double max_pos = 0.0, max_vel = 0.0;
	for (int arg = first; arg < argc; ++arg) {
		auto state = read_snapshot(argv[arg], localities);
		if (arg == first ? state.time != 0.0 : !(state.time > previous.time)) {
			fail("checkpoints must start at t=0 and advance in time");
		}
		if (regrid && state.step != 5LL * (arg - first)) {
			fail("expected consecutive post-regrid checkpoints starting at step zero");
		}
		// In code units G=1, the equal masses 0.004 are 0.2 apart, so omega=1.
		// Rotate the initial displacement (0.08, 0, -0.06) about the barycentre.
		double const x = 0.08 * std::cos(state.time) + 0.06 * std::sin(state.time);
		double const z = -0.06 * std::cos(state.time) + 0.08 * std::sin(state.time);
		for (int id = 0; id < 2; ++id) {
			auto const &p = state.particles[id];
			if (!(std::abs(p.mass - 0.004) < 1.0e-12)) fail("incorrect mass for ID " + std::to_string(id));
			double const sign = id == 0 ? 1.0 : -1.0;
			double const pos = std::hypot(p.pos[0] - 0.55 - sign * x, p.pos[1] - 0.35, p.pos[2] - sign * z) / 0.1;
			double const vel = std::hypot(p.vel[0] + sign * z, p.vel[1], p.vel[2] - sign * x) / 0.1;
			std::printf("t %.8g  ID %d  leaf %s  locality %d  relative position/velocity error %.4g %.4g\n",
				state.time, id, p.leaf.c_str(), p.owner, pos, vel);
			if (!std::isfinite(pos) || !std::isfinite(vel)) fail("nonfinite orbit");
			max_pos = std::max(max_pos, pos);
			max_vel = std::max(max_vel, vel);
			if (arg == first) continue;
			auto const &old = previous.particles[id];
			if (regrid) {
				// Between consecutive outputs there is one regrid, immediately before
				// the second snapshot. Compare the old and new meshes at the particle's
				// *same* endpoint position to exclude motion across an existing interface.
				if (old.leaf.size() != p.leaf.size() && old.leaf_contains(p.pos) &&
						!state.leaves.count(old.leaf) && !previous.leaves.count(p.leaf)) {
					bool const split = old.leaf.size() < p.leaf.size();
					std::printf("step %lld ID %d occupied leaf %s %s -> %s\n", state.step, id,
						split ? "split" : "merge", old.leaf.c_str(), p.leaf.c_str());
					// Require a later sample to verify continued evolution after each event.
					if (arg + 1 < argc) {
						entered_fine[id] |= split;
						entered_coarse[id] |= !split;
					}
				}
				continue;
			}
			// Rising through z=0 crosses the right-hand face at x=0.65, falling
			// crosses the left at x=0.45. Both endpoint leaves must share that point.
			bool const now_above = p.pos[2] >= 0.0;
			if (now_above == (old.pos[2] >= 0.0) ||
					!old.leaf_borders_crossing(now_above) || !p.leaf_borders_crossing(now_above)) {
				continue;
			}
			// Both leaves must exist with the same owners in both snapshots. A leaf split,
			// coarsening or load balance by itself cannot satisfy the handoff check.
			auto const source = state.leaves.find(old.leaf);
			auto const dest = previous.leaves.find(p.leaf);
			if (source != state.leaves.end() && source->second == old.owner &&
					dest != previous.leaves.end() && dest->second == p.owner &&
					(localities == 1 || old.owner != p.owner)) {
				// The octal node ID has one digit per level following the root digit.
				entered_fine[id] |= old.leaf.size() < p.leaf.size();
				entered_coarse[id] |= old.leaf.size() > p.leaf.size();
			}
		}
		previous = std::move(state);
	}
	std::printf("max relative position/velocity error %.5g %.5g\n", max_pos, max_vel);
	if (regrid) {
		if (previous.step != 20) {
			fail("last regrid checkpoint must be at step 20");
		}
	} else if (std::abs(previous.time - 2.0 * std::acos(-1.0)) > 1.0e-10) {
		fail("last checkpoint must be at one orbital period");
	}
	for (int id = 0; id < 2; ++id) {
		if (!entered_fine[id] || !entered_coarse[id]) {
			if (regrid) {
				fail("missing occupied-leaf split, merge or subsequent evolution for ID " + std::to_string(id));
			}
			fail("missing coarse/fine round trip for ID " + std::to_string(id) +
				(localities == 2 ? " across the locality boundary" : ""));
		}
	}
	if (max_pos > 1.0e-3 || max_vel > 1.0e-3) {
		fail("analytic orbit error exceeds 0.1 percent");
	}
	std::puts("PARTICLE ORBIT CHECK PASSED");
}

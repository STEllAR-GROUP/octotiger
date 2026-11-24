//  Copyright (c) 2026 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Independent check of the gravity that Octo-Tiger computes for gas and particles.
//
// The gravity solver models every leaf cell as a point mass at the cell centre and every particle as a
// point mass whose interactions use a softened kernel. This program reads a checkpoint, evaluates exactly
// that model by direct summation over all pairs, and compares the result with the potential and the
// accelerations stored in the checkpoint. The difference is the truncation error of the fast multipole
// method plus any error in the particle coupling.
//
// The softening kernels are implemented here from their published definitions and do not share code with
// the solver. A self test checks each force kernel against the derivative of its potential.
//
// The program also sums the stored forces on all cells and particles. The solver exchanges momentum
// pairwise, so the net force must vanish to rounding error.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include <silo.h>

namespace {

enum class softening {
	exact = 0, ruffert = 1, monaghan = 2, monaghan_multi = 3
};

struct point_mass {
	std::array<double, 3> x;
	double mass;
	std::array<double, 3> g;
	double phi;
	bool has_phi;
	int block;
	int cell;
};

struct tolerances {
	double particle_g = 1.0e-2;
	double particle_phi = 2.0e-3;
	double gas_g_rms = 2.0e-3;
	double gas_g_max = 1.0e-2;
	double gas_phi_rms = 1.0e-3;
	double momentum = 1.0e-10;
};

// Potential per unit mass of a unit point mass at distance r, in units where G = 1.
double potential_kernel(softening const type, double const r, double const h) {
	if (type == softening::exact) {
		return -1.0 / r;
	} else if (type == softening::ruffert) {
		// Ruffert (1993), A&A 280, 141, eq. 3: phi = -1 / sqrt(r^2 + eps^2 exp(-r^2 / eps^2)).
		double const r2 = r * r;
		double const h2 = h * h;
		return -1.0 / std::sqrt(r2 + h2 * std::exp(-r2 / h2));
	}
	// Monaghan (1992), ARA&A 30, 543: potential of the M4 cubic spline with support radius 2h.
	double const q = r / h;
	if (q < 1.0) {
		return (2.0 / 3.0 * q * q - 3.0 / 10.0 * std::pow(q, 4) + 1.0 / 10.0 * std::pow(q, 5) - 7.0 / 5.0) / h;
	} else if (q < 2.0) {
		return (4.0 / 3.0 * q * q - std::pow(q, 3) + 3.0 / 10.0 * std::pow(q, 4) - 1.0 / 30.0 * std::pow(q, 5) - 8.0 / 5.0
				+ 1.0 / (15.0 * q)) / h;
	}
	return -1.0 / r;
}

// Radial derivative of potential_kernel. The attraction per unit mass is this value, directed at the source.
double force_kernel(softening const type, double const r, double const h) {
	if (type == softening::exact) {
		return 1.0 / (r * r);
	} else if (type == softening::ruffert) {
		double const r2 = r * r;
		double const h2 = h * h;
		double const e = std::exp(-r2 / h2);
		return r * (1.0 - e) / std::pow(r2 + h2 * e, 1.5);
	}
	double const q = r / h;
	if (q < 1.0) {
		return (4.0 / 3.0 * q - 6.0 / 5.0 * std::pow(q, 3) + 1.0 / 2.0 * std::pow(q, 4)) / (h * h);
	} else if (q < 2.0) {
		return (8.0 / 3.0 * q - 3.0 * q * q + 6.0 / 5.0 * std::pow(q, 3) - 1.0 / 6.0 * std::pow(q, 4) - 1.0 / (15.0 * q * q))
				/ (h * h);
	}
	return 1.0 / (r * r);
}

// The force kernel must be the derivative of the potential kernel, and both must be continuous where the
// spline pieces meet and where the softened kernel joins the Newtonian one.
bool kernel_self_test() {
	bool ok = true;
	for (softening const type : { softening::exact, softening::ruffert, softening::monaghan }) {
		double const h = 0.37;
		for (double r = 0.02 * h; r < 4.0 * h; r += 0.013 * h) {
			double const dr = 1.0e-5 * h;
			double const numeric = (potential_kernel(type, r + dr, h) - potential_kernel(type, r - dr, h)) / (2.0 * dr);
			double const analytic = force_kernel(type, r, h);
			if (std::abs(numeric - analytic) > 1.0e-6 * std::max(std::abs(analytic), 1.0 / (h * h))) {
				std::printf("kernel self test: type %d, r/h = %e: d(phi)/dr = %e but force kernel = %e\n", int(type), r / h, numeric,
						analytic);
				ok = false;
			}
		}
		for (double const q : { 1.0, 2.0 }) {
			double const eps = 1.0e-9;
			double const jump_phi = potential_kernel(type, (q + eps) * h, h) - potential_kernel(type, (q - eps) * h, h);
			double const jump_f = force_kernel(type, (q + eps) * h, h) - force_kernel(type, (q - eps) * h, h);
			if (std::abs(jump_phi) > 1.0e-7 / h || std::abs(jump_f) > 1.0e-7 / (h * h)) {
				std::printf("kernel self test: type %d is discontinuous at r/h = %g\n", int(type), q);
				ok = false;
			}
		}
	}
	return ok;
}

template<class T>
T read_scalar(DBfile *db, char const *name) {
	T value { };
	if (DBReadVar(db, name, &value) != 0) {
		std::printf("unable to read %s\n", name);
		std::exit(2);
	}
	return value;
}

// Splits "file:/dir/object" into the file name and the directory inside it.
std::pair<std::string, std::string> split_block_name(std::string const &name) {
	size_t const colon = name.find(':');
	size_t const slash = name.rfind('/');
	if (colon == std::string::npos || slash == std::string::npos || slash < colon) {
		std::printf("unexpected block name %s\n", name.c_str());
		std::exit(2);
	}
	return {name.substr(0, colon), name.substr(colon + 1, slash - colon - 1)};
}

struct checkpoint {
	std::vector<point_mass> cells;
	std::vector<point_mass> particles;
	softening type = softening::exact;
	double h = 0.0;
	bool self_interact = false;
	double G = 0.0;
	std::map<std::string, int> block_of_dir;
	std::vector<std::array<double, 4>> block_geometry; // x0, y0, z0, dx
	int nx = 0;
};

checkpoint read_checkpoint(std::string const &name) {
	checkpoint data;
	DBfile *top = DBOpenReal(name.c_str(), DB_UNKNOWN, DB_READ);
	if (top == nullptr) {
		std::printf("unable to open %s\n", name.c_str());
		std::exit(2);
	}
	double const to_g = read_scalar<double>(top, "code_to_g");
	double const to_cm = read_scalar<double>(top, "code_to_cm");
	double const to_s = read_scalar<double>(top, "code_to_s");
	// The checkpoint is written in cgs units. Octo-Tiger's code units have G = 1.
	data.G = to_cm * to_cm * to_cm / (to_g * to_s * to_s);
	long long const n_species = read_scalar<long long>(top, "n_species");
	if (DBInqVarExists(top, "particles")) {
		data.type = softening(read_scalar<long long>(top, "particles_smoothing"));
		data.h = read_scalar<double>(top, "particles_smoothing_length") * to_cm;
		data.self_interact = read_scalar<long long>(top, "particles_self_interact") != 0;
	}
	std::map<std::string, DBfile*> files;
	auto const open_data = [&files](std::string const &file) {
		auto iter = files.find(file);
		if (iter == files.end()) {
			DBfile *db = DBOpenReal(file.c_str(), DB_UNKNOWN, DB_READ);
			if (db == nullptr) {
				std::printf("unable to open %s\n", file.c_str());
				std::exit(2);
			}
			iter = files.emplace(file, db).first;
		}
		return iter->second;
	};

	// The order of the subgrids in the checkpoint depends on the run. Sort them so that the sample of gas
	// cells is the same for every checkpoint of the same mesh.
	DBmultimesh *mesh = DBGetMultimesh(top, "quadmesh");
	std::vector<std::string> mesh_names(mesh->meshnames, mesh->meshnames + mesh->nblocks);
	std::sort(mesh_names.begin(), mesh_names.end());
	for (int b = 0; b < mesh->nblocks; ++b) {
		auto const [file, dir] = split_block_name(mesh_names[b]);
		DBfile *db = open_data(file);
		DBquadmesh *quad = DBGetQuadmesh(db, (dir + "/quadmesh").c_str());
		int const nx = quad->dims[0] - 1;
		data.nx = nx;
		double const *X = static_cast<double const*>(quad->coords[0]);
		double const *Y = static_cast<double const*>(quad->coords[1]);
		double const *Z = static_cast<double const*>(quad->coords[2]);
		double const dx = X[1] - X[0];
		data.block_of_dir[dir] = b;
		data.block_geometry.push_back( { X[0], Y[0], Z[0], dx });
		int const n = nx * nx * nx;
		std::vector<double> rho(n, 0.0);
		for (long long s = 1; s <= n_species; ++s) {
			DBquadvar *var = DBGetQuadvar(db, (dir + "/rho_" + std::to_string(s)).c_str());
			double const *vals = static_cast<double const*>(var->vals[0]);
			for (int i = 0; i < n; ++i) {
				rho[i] += vals[i];
			}
			DBFreeQuadvar(var);
		}
		DBquadvar *gx = DBGetQuadvar(db, (dir + "/gx").c_str());
		DBquadvar *gy = DBGetQuadvar(db, (dir + "/gy").c_str());
		DBquadvar *gz = DBGetQuadvar(db, (dir + "/gz").c_str());
		DBquadvar *pot = DBGetQuadvar(db, (dir + "/pot").c_str());
		for (int i = 0; i < n; ++i) {
			// The first index runs fastest in the output.
			int const ix = i % nx;
			int const iy = (i / nx) % nx;
			int const iz = i / (nx * nx);
			point_mass c;
			c.x = { X[0] + (ix + 0.5) * dx, Y[0] + (iy + 0.5) * dx, Z[0] + (iz + 0.5) * dx };
			c.mass = rho[i] * dx * dx * dx;
			c.g = { static_cast<double const*>(gx->vals[0])[i], static_cast<double const*>(gy->vals[0])[i],
					static_cast<double const*>(gz->vals[0])[i] };
			c.has_phi = rho[i] > 0.0;
			c.phi = c.has_phi ? static_cast<double const*>(pot->vals[0])[i] / rho[i] : 0.0;
			c.block = b;
			c.cell = i;
			data.cells.push_back(c);
		}
		DBFreeQuadvar(gx);
		DBFreeQuadvar(gy);
		DBFreeQuadvar(gz);
		DBFreeQuadvar(pot);
		DBFreeQuadmesh(quad);
	}
	DBFreeMultimesh(mesh);

	long long const particle_count = DBInqVarExists(top, "particle_count") ? read_scalar<long long>(top, "particle_count") : 0;
	if (particle_count > 0) {
		DBmultimesh *points = DBGetMultimesh(top, "pointmesh");
		for (int b = 0; b < points->nblocks; ++b) {
			auto const [file, dir] = split_block_name(points->meshnames[b]);
			DBfile *db = open_data(file);
			// The particles of the subgrid in directory D are stored in directory Dp.
			auto const owner = data.block_of_dir.find(dir.substr(0, dir.size() - 1));
			if (owner == data.block_of_dir.end()) {
				std::printf("particle block %s has no subgrid\n", dir.c_str());
				std::exit(2);
			}
			auto const &geom = data.block_geometry[owner->second];
			DBpointmesh *pm = DBGetPointmesh(db, (dir + "/pointmesh").c_str());
			DBmeshvar *mass = DBGetPointvar(db, (dir + "/p_mass").c_str());
			DBmeshvar *phi = DBGetPointvar(db, (dir + "/p_pot").c_str());
			DBmeshvar *gx = DBGetPointvar(db, (dir + "/p_gx").c_str());
			DBmeshvar *gy = DBGetPointvar(db, (dir + "/p_gy").c_str());
			DBmeshvar *gz = DBGetPointvar(db, (dir + "/p_gz").c_str());
			for (int i = 0; i < pm->nels; ++i) {
				point_mass p;
				std::array<int, 3> index;
				for (int d = 0; d < 3; ++d) {
					p.x[d] = static_cast<double const*>(pm->coords[d])[i];
					index[d] = std::min(std::max(int((p.x[d] - geom[d]) / geom[3]), 0), data.nx - 1);
				}
				p.mass = static_cast<double const*>(mass->vals[0])[i];
				p.phi = static_cast<double const*>(phi->vals[0])[i];
				p.has_phi = true;
				p.g = { static_cast<double const*>(gx->vals[0])[i], static_cast<double const*>(gy->vals[0])[i],
						static_cast<double const*>(gz->vals[0])[i] };
				p.block = owner->second;
				p.cell = index[0] + data.nx * (index[1] + data.nx * index[2]);
				data.particles.push_back(p);
			}
			DBFreePointmesh(pm);
			DBFreeMeshvar(mass);
			DBFreeMeshvar(phi);
			DBFreeMeshvar(gx);
			DBFreeMeshvar(gy);
			DBFreeMeshvar(gz);
		}
		DBFreeMultimesh(points);
	}
	for (auto &entry : files) {
		DBClose(entry.second);
	}
	DBClose(top);
	return data;
}

struct field {
	double phi = 0.0;
	std::array<double, 3> g = { 0.0, 0.0, 0.0 };
};

// Direct sum at the position of a target. Interactions between a particle and its own cell, and between
// particles that share a cell, are part of the model only when self interaction is enabled.
field direct_sum(checkpoint const &data, point_mass const &target, bool const target_is_particle) {
	field f;
	auto const add = [&f, &target, &data](point_mass const &source, softening const type) {
		std::array<double, 3> const d = { target.x[0] - source.x[0], target.x[1] - source.x[1], target.x[2] - source.x[2] };
		double const r = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
		if (r == 0.0) {
			return;
		}
		f.phi += data.G * source.mass * potential_kernel(type, r, data.h);
		double const a = data.G * source.mass * force_kernel(type, r, data.h) / r;
		for (int k = 0; k < 3; ++k) {
			f.g[k] -= a * d[k];
		}
	};
	for (auto const &c : data.cells) {
		bool const same_cell = c.block == target.block && c.cell == target.cell;
		if (!target_is_particle) {
			if (!same_cell) {
				add(c, softening::exact);
			}
		} else if (!same_cell || data.self_interact) {
			add(c, data.type);
		}
	}
	for (auto const &p : data.particles) {
		bool const same_cell = p.block == target.block && p.cell == target.cell;
		if (&p == &target) {
			continue;
		}
		if (!same_cell || data.self_interact) {
			add(p, data.type);
		}
	}
	return f;
}

double norm(std::array<double, 3> const &v) {
	return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

bool report(char const *label, double const value, double const limit) {
	bool const ok = value <= limit;
	std::printf("%-46s %12.5e   (limit %9.2e)   %s\n", label, value, limit, ok ? "ok" : "EXCEEDED");
	return ok;
}

}

int main(int argc, char *argv[]) {
	if (argc < 2) {
		std::printf("usage: particle_gravity_check <checkpoint.silo> [--gas_stride=N] [--expect_particles=N] [--dump=file]\n"
				"       [--tol_particle_g=x] [--tol_particle_phi=x] [--tol_gas_g_rms=x] [--tol_gas_g_max=x]\n"
				"       [--tol_gas_phi_rms=x] [--tol_momentum=x]\n");
		return 2;
	}
	tolerances tol;
	int gas_stride = 37;
	std::string dump_name;
	long long expect_particles = -1;
	for (int i = 2; i < argc; ++i) {
		std::string const arg = argv[i];
		size_t const eq = arg.find('=');
		std::string const key = arg.substr(0, eq);
		double const value = eq == std::string::npos ? 0.0 : std::atof(arg.c_str() + eq + 1);
		if (key == "--gas_stride") {
			gas_stride = std::max(1, int(value));
		} else if (key == "--dump") {
			dump_name = arg.substr(eq + 1);
		} else if (key == "--expect_particles") {
			expect_particles = static_cast<long long>(value);
		} else if (key == "--tol_particle_g") {
			tol.particle_g = value;
		} else if (key == "--tol_particle_phi") {
			tol.particle_phi = value;
		} else if (key == "--tol_gas_g_rms") {
			tol.gas_g_rms = value;
		} else if (key == "--tol_gas_g_max") {
			tol.gas_g_max = value;
		} else if (key == "--tol_gas_phi_rms") {
			tol.gas_phi_rms = value;
		} else if (key == "--tol_momentum") {
			tol.momentum = value;
		} else {
			std::printf("unknown argument %s\n", arg.c_str());
			return 2;
		}
	}
	bool ok = kernel_self_test();
	std::printf("softening kernel self test: %s\n", ok ? "ok" : "FAILED");

	checkpoint const data = read_checkpoint(argv[1]);
	static char const *const type_names[] = { "EXACT", "RUFFERT", "MONAGHAN", "MONAGHAN_MULTI" };
	std::printf("%zu leaf cells, %zu particles, softening %s, length %e cm, self interaction %s\n", data.cells.size(),
			data.particles.size(), type_names[int(data.type)], data.h, data.self_interact ? "on" : "off");
	if (expect_particles >= 0 && static_cast<long long>(data.particles.size()) != expect_particles) {
		std::printf("expected %lld particles but the checkpoint holds %zu\n", expect_particles, data.particles.size());
		ok = false;
	}

	// Net force. Sum of |F| is the scale: the individual forces cancel.
	std::array<double, 3> net = { 0.0, 0.0, 0.0 };
	double scale = 0.0;
	std::array<double, 3> net_particles = { 0.0, 0.0, 0.0 };
	for (auto const &c : data.cells) {
		for (int k = 0; k < 3; ++k) {
			net[k] += c.mass * c.g[k];
		}
		scale += c.mass * norm(c.g);
	}
	for (auto const &p : data.particles) {
		for (int k = 0; k < 3; ++k) {
			net[k] += p.mass * p.g[k];
			net_particles[k] += p.mass * p.g[k];
		}
		scale += p.mass * norm(p.g);
	}
	std::printf("net force on particles (%e, %e, %e), on everything (%e, %e, %e), sum of magnitudes %e\n", net_particles[0],
			net_particles[1], net_particles[2], net[0], net[1], net[2], scale);
	ok = report("net force / sum of force magnitudes", scale > 0.0 ? norm(net) / scale : 0.0, tol.momentum) && ok;

	// Particles: every particle is compared.
	double worst_g = 0.0;
	double worst_phi = 0.0;
	for (size_t i = 0; i < data.particles.size(); ++i) {
		auto const &p = data.particles[i];
		field const ref = direct_sum(data, p, true);
		std::array<double, 3> const diff = { p.g[0] - ref.g[0], p.g[1] - ref.g[1], p.g[2] - ref.g[2] };
		double const err_g = norm(diff) / norm(ref.g);
		double const err_phi = std::abs(p.phi - ref.phi) / std::abs(ref.phi);
		std::printf("particle %zu at (%e, %e, %e): g = (%e, %e, %e), reference (%e, %e, %e), relative error %e; "
				"phi = %e, reference %e, relative error %e\n", i, p.x[0], p.x[1], p.x[2], p.g[0], p.g[1], p.g[2], ref.g[0], ref.g[1],
				ref.g[2], err_g, p.phi, ref.phi, err_phi);
		worst_g = std::max(worst_g, err_g);
		worst_phi = std::max(worst_phi, err_phi);
	}
	if (!data.particles.empty()) {
		ok = report("particle acceleration, worst relative error", worst_g, tol.particle_g) && ok;
		ok = report("particle potential, worst relative error", worst_phi, tol.particle_phi) && ok;
	}

	// Gas: a regular sample of the cells that carry mass.
	double sum_dg2 = 0.0;
	double sum_g2 = 0.0;
	double max_dg = 0.0;
	double max_g = 0.0;
	double sum_dphi2 = 0.0;
	double sum_phi2 = 0.0;
	size_t samples = 0;
	size_t worst = 0;
	field worst_ref;
	// Optional table of the sampled cells: position, cell width, mass, stored and reference acceleration.
	FILE *dump = dump_name.empty() ? nullptr : std::fopen(dump_name.c_str(), "wt");
	for (size_t i = 0; i < data.cells.size(); i += gas_stride) {
		auto const &c = data.cells[i];
		field const ref = direct_sum(data, c, false);
		std::array<double, 3> const diff = { c.g[0] - ref.g[0], c.g[1] - ref.g[1], c.g[2] - ref.g[2] };
		sum_dg2 += norm(diff) * norm(diff);
		sum_g2 += norm(ref.g) * norm(ref.g);
		if (dump != nullptr) {
			std::fprintf(dump, "%.9e %.9e %.9e %.6e %.6e %.9e %.9e %.9e %.9e %.9e %.9e\n", c.x[0], c.x[1], c.x[2],
					data.block_geometry[c.block][3], c.mass, c.g[0], c.g[1], c.g[2], ref.g[0], ref.g[1], ref.g[2]);
		}
		if (norm(diff) > max_dg) {
			max_dg = norm(diff);
			worst = i;
			worst_ref = ref;
		}
		max_g = std::max(max_g, norm(ref.g));
		if (c.has_phi) {
			sum_dphi2 += (c.phi - ref.phi) * (c.phi - ref.phi);
			sum_phi2 += ref.phi * ref.phi;
		}
		++samples;
	}
	if (dump != nullptr) {
		std::fclose(dump);
	}
	std::printf("%zu gas cells sampled\n", samples);
	{
		auto const &c = data.cells[worst];
		std::printf("largest gas acceleration error at (%e, %e, %e), cell width %e: g = (%e, %e, %e), reference (%e, %e, %e)\n",
				c.x[0], c.x[1], c.x[2], data.block_geometry[c.block][3], c.g[0], c.g[1], c.g[2], worst_ref.g[0], worst_ref.g[1],
				worst_ref.g[2]);
	}
	ok = report("gas acceleration, rms error / rms value", std::sqrt(sum_dg2 / sum_g2), tol.gas_g_rms) && ok;
	ok = report("gas acceleration, largest error / largest value", max_dg / max_g, tol.gas_g_max) && ok;
	ok = report("gas potential, rms error / rms value", std::sqrt(sum_dphi2 / sum_phi2), tol.gas_phi_rms) && ok;

	std::printf("%s\n", ok ? "PARTICLE GRAVITY CHECK PASSED" : "PARTICLE GRAVITY CHECK FAILED");
	return ok ? 0 : 1;
}

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <ctime>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <hpx/config/compiler_specific.hpp>
#if !defined(HPX_COMPUTE_DEVICE_CODE)
#include <hpx/modules/runtime_local.hpp>
#include <sys/stat.h>

#include "octotiger/io/silo.hpp"
#include "octotiger/node_registry.hpp"
#include "octotiger/physcon.hpp"

static const auto &localities = options::all_localities;

static void check_silo(int status) {
	if (status < 0) {
		const auto *function = DBErrFuncname();
		const auto *error = DBErrString();
		throw std::runtime_error(std::string("SILO output failed in ") + (function ? function : "unknown function")
			+ ": " + (error ? error : "unknown error"));
	}
}

static std::string output_path(const std::string &fname) {
	return (std::filesystem::path(opts().data_dir) / fname).string() + ".silo";
}

static auto open_output_file(const std::string &path, bool append = false) {
	DBfile *db = append ? DBOpenReal(path.c_str(), SILO_DRIVER, DB_APPEND)
	                    : DBCreateReal(path.c_str(), DB_CLOBBER, DB_LOCAL, "Octo-tiger", SILO_DRIVER);
	if (!db) {
		throw std::runtime_error("Unable to open SILO output file " + path);
	}
	return std::unique_ptr<DBfile, decltype(&DBClose)>(db, DBClose);
}

class silo_options {
	std::unique_ptr<DBoptlist, decltype(&DBFreeOptlist)> list;

public:
	explicit silo_options(int capacity) : list(DBMakeOptlist(capacity), DBFreeOptlist) {
		if (!list) {
			throw std::runtime_error("Cannot create SILO option list");
		}
	}

	void add(int option, void *value) {
		check_silo(DBAddOption(list.get(), option, value));
	}

	operator DBoptlist *() const {
		return list.get();
	}
};

template<class T>
struct write_silo_var {
	void operator()(DBfile *db, const char *name, T var) const {
		int one = 1;
		check_silo(DBWrite(db, name, &var, &one, 1, db_type<T>::d));
	}
};

struct node_list_t;

void output_stage1();
node_list_t output_stage2();
void output_stage3(std::string fname, int cycle, int gn, int gb, int ge, double dtime);

HPX_PLAIN_ACTION(output_stage1, output_stage1_action);
HPX_PLAIN_ACTION(output_stage2, output_stage2_action);
HPX_PLAIN_ACTION(output_stage3, output_stage3_action);

struct node_list_t {
	std::vector<node_location::node_id> silo_leaves;
	std::vector<int> group_num;
	std::vector<node_location::node_id> all;
	std::vector<integer> positions;
	std::vector<std::vector<double>> extents;
	template<class Arc>
	void serialize(Arc &arc, unsigned) {
		arc & silo_leaves;
		arc & all;
		arc & positions;
		arc & extents;
	}
};

struct mesh_vars_t {
	std::vector<silo_var_t> vars;
	std::vector<silo_var_t> ghost_vars;
	std::vector<std::pair<std::string, real>> outflow;
	std::string mesh_name;
	std::vector<std::vector<real>> X;
	std::array<std::vector<real>, NDIM> ghost_X;
	std::array<int, NDIM> X_dims;
	std::array<int, NDIM> var_dims;
	node_location location;
	mesh_vars_t(mesh_vars_t&&) = default;
	mesh_vars_t(const node_location &loc) :
			X(NDIM), location(loc) {
		const int nx = INX;
		X_dims[0] = X_dims[1] = X_dims[2] = nx + 1;
		var_dims[0] = var_dims[1] = var_dims[2] = nx;
		const real dx = 2.0 * opts().xscale / nx / (1 << loc.level());
		for (int d = 0; d < NDIM; d++) {
			const int d0 = d;
			X[d0].resize(X_dims[d0]);
			const real o = loc.x_location(d) * opts().xscale;
			for (int i = 0; i < X_dims[d0]; i++) {
				X[d0][i] = (o + i * dx) * opts().code_to_cm;
			}
			if (opts().silo_ghost_zones) {
				ghost_X[d].resize(H_NX + 1);
				for (int i = 0; i <= H_NX; i++) {
					ghost_X[d][i] = (o + (i - H_BW) * dx) * opts().code_to_cm;
				}
			}
		}
		mesh_name = oct_to_str(loc.to_id());
	}
};

// This is a snapshot of stored halos, including physical-boundary and AMR
// halos. It deliberately does not exchange or reconstruct boundary values.
static void write_hydro_ghosts(DBfile *db, mesh_vars_t const &snapshot, int cycle, double time) {
	check_silo(DBMkDir(db, "hydro_ghosts"));
	check_silo(DBSetDir(db, "hydro_ghosts"));
	real const *coordinate_data[NDIM];
	int node_dims[NDIM];
	int zone_dims[NDIM];
	int offsets[NDIM];
	for (int d = 0; d < NDIM; d++) {
		node_dims[d] = H_NX + 1;
		zone_dims[d] = H_NX;
		offsets[d] = H_BW;
		coordinate_data[d] = snapshot.ghost_X[d].data();
	}
	int hidden = 1;
	silo_options mesh_options(5);
	mesh_options.add(DBOPT_CYCLE, &cycle);
	mesh_options.add(DBOPT_DTIME, &time);
	mesh_options.add(DBOPT_LO_OFFSET, offsets);
	mesh_options.add(DBOPT_HI_OFFSET, offsets);
	mesh_options.add(DBOPT_HIDE_FROM_GUI, &hidden);
	char const *coordinate_names[NDIM] = {"x", "y", "z"};
	check_silo(DBPutQuadmesh(db, "mesh", coordinate_names, coordinate_data, node_dims,
		NDIM, DB_DOUBLE, DB_COLLINEAR, mesh_options));

	silo_options variable_options(3);
	variable_options.add(DBOPT_CYCLE, &cycle);
	variable_options.add(DBOPT_DTIME, &time);
	variable_options.add(DBOPT_HIDE_FROM_GUI, &hidden);
	for (auto const &field : snapshot.ghost_vars) {
		check_silo(DBPutQuadvar1(db, field.name(), "mesh", field.data(), zone_dims,
			NDIM, nullptr, 0, DB_DOUBLE, DB_ZONECENT, variable_options));
	}
	std::vector<int> regions(H_N3);
	std::vector<int> ghosts(H_N3);
	std::vector<int> levels(H_N3, snapshot.location.level());
	int index = 0;
	for (int z = 0; z < H_NX; z++) {
		int const sz = z < H_BW ? -1 : (z >= H_BW + INX ? 1 : 0);
		for (int y = 0; y < H_NX; y++) {
			int const sy = y < H_BW ? -1 : (y >= H_BW + INX ? 1 : 0);
			for (int x = 0; x < H_NX; x++) {
				int const sx = x < H_BW ? -1 : (x >= H_BW + INX ? 1 : 0);
				int const direction = (sx + 1) + 3 * (sy + 1) + 9 * (sz + 1);
				regions[index] = direction == 13 ? 0 : (direction < 13 ? direction + 1 : direction);
				ghosts[index] = direction != 13;
				index++;
			}
		}
	}
	check_silo(DBPutQuadvar1(db, "is_ghost", "mesh", ghosts.data(), zone_dims,
		NDIM, nullptr, 0, DB_INT, DB_ZONECENT, variable_options));
	check_silo(DBPutQuadvar1(db, "ghost_region", "mesh", regions.data(), zone_dims,
		NDIM, nullptr, 0, DB_INT, DB_ZONECENT, variable_options));
	check_silo(DBPutQuadvar1(db, "level", "mesh", levels.data(), zone_dims,
		NDIM, nullptr, 0, DB_INT, DB_ZONECENT, variable_options));
	check_silo(DBSetDir(db, ".."));
}

static void write_hydro_ghost_multimesh(DBfile *db, std::string const &filename,
		std::vector<std::pair<int, node_location>> const &blocks, int cycle, double time) {
	check_silo(DBMkDir(db, "hydro_ghosts"));
	check_silo(DBSetDir(db, "hydro_ghosts"));
	std::vector<std::string> prefixes;
	for (auto const &block : blocks) {
		prefixes.push_back(filename + ".silo.data/" + std::to_string(block.first)
			+ ".silo:/" + oct_to_str(block.second.to_id()) + "/hydro_ghosts/");
	}
	std::vector<std::string> references(blocks.size());
	std::vector<char const *> names(blocks.size());
	std::vector<int> types(blocks.size(), DB_QUADMESH);
	for (size_t i = 0; i < blocks.size(); i++) {
		references[i] = prefixes[i] + "mesh";
		names[i] = references[i].c_str();
	}
	silo_options mesh_options(2);
	mesh_options.add(DBOPT_CYCLE, &cycle);
	mesh_options.add(DBOPT_DTIME, &time);
	// The expanded blocks overlap. Do not reuse the ordinary mesh's abutting
	// designation, interior-only bounds, zone counts, or variable extrema.
	check_silo(DBPutMultimesh(db, "mesh", blocks.size(), names.data(), types.data(), mesh_options));
	auto field_names = grid::get_hydro_field_names();
	field_names.insert(field_names.end(), {"is_ghost", "ghost_region", "level"});
	std::fill(types.begin(), types.end(), DB_QUADVAR);
	char mesh_name[] = "/hydro_ghosts/mesh";
	silo_options variable_options(3);
	variable_options.add(DBOPT_CYCLE, &cycle);
	variable_options.add(DBOPT_DTIME, &time);
	variable_options.add(DBOPT_MMESH_NAME, mesh_name);
	for (auto const &field : field_names) {
		for (size_t i = 0; i < blocks.size(); i++) {
			references[i] = prefixes[i] + field;
			names[i] = references[i].c_str();
		}
		check_silo(DBPutMultivar(db, field.c_str(), blocks.size(), names.data(), types.data(), variable_options));
	}
	char const policy[] = "stored_at_output_request_no_halo_refresh";
	int policy_size = sizeof(policy);
	check_silo(DBWrite(db, "snapshot_policy", policy, &policy_size, 1, DB_CHAR));
	write_silo_var<integer>()(db, "allocated_ghost_width", H_BW);
	check_silo(DBSetDir(db, "/"));
}

struct mesh_vars_t;

static std::vector<mesh_vars_t> all_mesh_vars;
static std::vector<hpx::future<mesh_vars_t>> futs_;
static int nsteps;
static int time_elapsed;

static time_t start_time = time(nullptr);
static integer start_step = 0;
static int timestamp;
static int steps_elapsed;
static const int HOST_NAME_LEN = 100;

void output_stage1() {
	printf("Opening output stage 1 on locality %i\n", hpx::get_locality_id());
  if (opts().idle_rates == 1) {
    grid::set_idle_rate();
  }
	futs_.clear();
	for (auto i = node_registry::begin(); i != node_registry::end(); ++i) {
		const auto node_ptr_ = GET(i->second.get_ptr());
		if (!node_ptr_->refined()) {
			futs_.push_back(hpx::async(hpx::launch::async_policy(hpx::threads::thread_priority::boost), [](node_location loc, node_registry::node_ptr ptr) {
				const auto this_ptr = ptr.get_ptr().get();
				assert(this_ptr);
				mesh_vars_t rc(loc);
				const grid &gridref = this_ptr->get_hydro_grid();
				rc.vars = gridref.var_data();
				if (opts().silo_ghost_zones) {
					rc.ghost_vars = gridref.hydro_ghost_data();
				}
				rc.outflow = gridref.get_outflows();
				return rc;
			}, i->first, i->second));
		}
	}
	printf("Closing output stage 1 on locality %i\n", hpx::get_locality_id());
}

node_list_t output_stage2() {
	printf("Opening output stage 2 on locality %i\n", hpx::get_locality_id());
	const int nfields = grid::get_field_names().size();
	all_mesh_vars.reserve(futs_.size());
	for (auto &this_fut : futs_) {
		all_mesh_vars.push_back(std::move(GET(this_fut)));
	}
	std::vector<node_location::node_id> ids;
	node_list_t nl;
	nl.extents.resize(nfields);
	ids.reserve(all_mesh_vars.size());
	for (int f = 0; f < nfields; f++) {
		nl.extents[f].reserve(all_mesh_vars.size() * 2);
	}
	for (const auto &mv : all_mesh_vars) {
		ids.push_back(mv.location.to_id());
		for (int f = 0; f < nfields; f++) {
			//		printf( "%s %e %e\n", mv.vars[f].name(), mv.vars[f].min(), mv.vars[f].max());
			nl.extents[f].push_back(mv.vars[f].min());
			nl.extents[f].push_back(mv.vars[f].max());
		}

	}
	std::vector<node_location::node_id> all;
	std::vector<integer> positions;
	all.reserve(node_registry::size());
	positions.reserve(node_registry::size());
	for (auto i = node_registry::begin(); i != node_registry::end(); ++i) {
		all.push_back(i->first.to_id());
		positions.push_back(i->second.get_ptr().get()->get_position());
	}
	nl.silo_leaves = std::move(ids);
	nl.all = std::move(all);
	nl.positions = std::move(positions);
	printf("Closing output stage 2 on locality %i\n", hpx::get_locality_id());
	return nl;
}

void output_stage3(std::string fname, int cycle, int gn, int gb, int ge, double dtime) {
	printf("Opening output stage 3 on locality %i\n", hpx::get_locality_id());
	const int this_id = hpx::get_locality_id();
	const std::string this_fname = output_path(fname) + ".data/" + std::to_string(gn) + ".silo";
	hpx::threads::run_as_os_thread([&]() {
		auto file = open_output_file(this_fname, this_id != gb);
		auto *db = file.get();
		float ftime = dtime;
		int one = 1;
		int opt1 = DB_CARTESIAN;
		int planar = DB_VOLUME;
		char xstr[2] = { 'x', '\0' };
		char ystr[2] = { 'y', '\0' };
		char zstr[2] = { 'z', '\0' };

		silo_options optlist_mesh(9);
		optlist_mesh.add(DBOPT_COORDSYS, &opt1);
		optlist_mesh.add(DBOPT_CYCLE, &cycle);
		optlist_mesh.add(DBOPT_XLABEL, xstr);
		optlist_mesh.add(DBOPT_YLABEL, ystr);
		optlist_mesh.add(DBOPT_ZLABEL, zstr);
		optlist_mesh.add(DBOPT_PLANAR, &planar);
		optlist_mesh.add(DBOPT_TIME, &ftime);
		optlist_mesh.add(DBOPT_DTIME, &dtime);
		// TODO: XUNITS. YUNITS, ZUNITS
		optlist_mesh.add(DBOPT_HIDE_FROM_GUI, &one);

		const char *coord_names[] = { "x", "y", "z" };
		constexpr int data_type = DB_DOUBLE;
		constexpr int ndim = NDIM;
		constexpr int coord_type = DB_COLLINEAR;
		for (const auto &mesh_vars : all_mesh_vars) {
			const auto &X = mesh_vars.X;
			const real *coords[NDIM];
			for (int d = 0; d < NDIM; d++) {
				coords[d] = X[d].data();
			}
			const auto &dir_name = mesh_vars.mesh_name.c_str();
			check_silo(DBMkDir(db, dir_name));
			check_silo(DBSetDir(db, dir_name));
			check_silo(DBPutQuadmesh(db, "quadmesh", coord_names, coords, mesh_vars.X_dims.data(), ndim, data_type, coord_type, optlist_mesh));

			for (integer m = 0; m != mesh_vars.vars.size(); m++) {
				silo_options optlist_var(7);
				optlist_var.add(DBOPT_COORDSYS, &opt1);
				optlist_var.add(DBOPT_CYCLE, &cycle);
				optlist_var.add(DBOPT_TIME, &ftime);
				optlist_var.add(DBOPT_DTIME, &dtime);
				// TODO: UNITS
				optlist_var.add(DBOPT_HIDE_FROM_GUI, &one);

				const auto &o = mesh_vars.vars[m];
				const bool is_hydro = grid::is_hydro_field(o.name());
				if (is_hydro) {
					real outflow = mesh_vars.outflow[m].second;
					write_silo_var<real> f;
					f(db, outflow_name(o.name()).c_str(), outflow);
					optlist_var.add(DBOPT_CONSERVED, &one);
					optlist_var.add(DBOPT_EXTENSIVE, &one);
				}
				//			if( std::strcmp(o.name(),"fx")==0 ) {
//							for( int i = 0; i < INX*INX*INX; i++) {
//								printf( "%e\n", o(i));
//							}
				//				}
				check_silo(DBPutQuadvar1(db, o.name(), "quadmesh", o.data(), mesh_vars.var_dims.data(), ndim, nullptr, 0, DB_DOUBLE, DB_ZONECENT, optlist_var));
			}
			if (!mesh_vars.ghost_vars.empty()) {
				write_hydro_ghosts(db, mesh_vars, cycle, dtime);
			}
			check_silo(DBSetDir(db, "/"));
		}
		check_silo(DBClose(file.release()));
	}).get();
	all_mesh_vars.clear();
	if (this_id < ge - 1) {
		auto f = hpx::async<output_stage3_action>(hpx::launch::async_policy(hpx::threads::thread_priority::boost), localities[this_id + 1], fname, cycle, gn, gb, ge, dtime);

		GET(f);
	}
	printf("Closing output stage 3 on locality %i\n", hpx::get_locality_id());
}

// Unit conversions, rotation and refinement can change while the group files
// are being written. Take a single snapshot from the root for all localities.
struct output_metadata {
	node_list_t nodes;
	real eos_a = physcon().A;
	real eos_b = physcon().B;
	real gravity_constant = physcon().G;
	real code_to_g = opts().code_to_g;
	real code_to_cm = opts().code_to_cm;
	real code_to_s = opts().code_to_s;
	real omega = grid::get_omega();
	real xscale = opts().xscale;
	real refinement_floor = opts().refinement_floor;
	real cgs_time;
	real rotational_time;
	real rotation_phase;
	std::vector<std::pair<std::string, std::string>> scalar_expressions = grid::get_scalar_expressions();

	explicit output_metadata(const node_server &root)
		: cgs_time(root.get_time() * code_to_s)
		, rotational_time(opts().problem == DWD ? root.get_rotation_count() : cgs_time)
		, rotation_phase(root.get_rotation_phase()) {}
};

void output_stage4(const std::string &fname, int cycle, output_metadata &snapshot) {
	auto &nodes = snapshot.nodes;
	if (nodes.silo_leaves.empty() || nodes.group_num.size() != nodes.silo_leaves.size()) {
		throw std::runtime_error("Expected one SILO block entry per current leaf");
	}
	printf("Opening output stage 4 on locality %i\n", hpx::get_locality_id());
	const int nfields = grid::get_field_names().size();
	const std::string this_fname = output_path(fname);
	hpx::threads::run_as_os_thread([&]() {
		auto file = open_output_file(this_fname);
		auto *db = file.get();
		double dtime = snapshot.cgs_time;
		float ftime = dtime;
		std::vector<std::pair<int, node_location>> node_locs;
		node_locs.reserve(nodes.silo_leaves.size());
		int j = 0;
		for (auto &i : nodes.silo_leaves) {
			node_location nloc;
			nloc.from_id(i);
			node_locs.push_back(std::make_pair(nodes.group_num[j], nloc));
			j++;
		}
		const auto top_field_names = grid::get_field_names();
		const auto basename = std::filesystem::path(fname).filename().string();
		// Reuse each path buffer for the mesh and all of its variables.
		const int n_total_domains = node_locs.size();
		std::vector<std::string> paths;
		paths.reserve(n_total_domains);
		for (const auto &block : node_locs) {
			paths.push_back(basename + ".silo.data/" + std::to_string(block.first)
				+ ".silo:/" + oct_to_str(block.second.to_id()) + "/quadmesh");
		}
		std::vector<const char *> references;
		references.reserve(n_total_domains);
		for (const auto &path : paths) {
			references.push_back(path.c_str());
		}

		int mesh_type = DB_QUADMESH;
		int one = 1;
		int dj = DB_ABUTTING;
		int six = 2 * NDIM;
		std::vector<double> extents;
		extents.reserve(node_locs.size() * 6);
		for (const auto &n0 : node_locs) {
			const auto &n = n0.second;
			const real scale = snapshot.xscale * snapshot.code_to_cm;
			const double xmin = n.x_location(0) * scale;
			const double ymin = n.x_location(1) * scale;
			const double zmin = n.x_location(2) * scale;
			const double d = TWO / real(1 << n.level()) * scale;
			const double xmax = xmin + d;
			const double ymax = ymin + d;
			const double zmax = zmin + d;
			extents.push_back(xmin);
			extents.push_back(ymin);
			extents.push_back(zmin);
			extents.push_back(xmax);
			extents.push_back(ymax);
			extents.push_back(zmax);
		}
		int three = 3;
		int two = 2;
		silo_options optlist(9);
		optlist.add(DBOPT_CYCLE, &cycle);
		optlist.add(DBOPT_TIME, &ftime);
		optlist.add(DBOPT_DTIME, &dtime);
		optlist.add(DBOPT_EXTENTS_SIZE, &six);
		optlist.add(DBOPT_EXTENTS, extents.data());
		// The group numbers are now in the paths. Use this snapshot's
		// one integer per leaf for zone counts, then for variable types.
		auto &block_data = nodes.group_num;
		std::fill(block_data.begin(), block_data.end(), INX * INX * INX);
		optlist.add(DBOPT_ZONECOUNTS, block_data.data());
		optlist.add(DBOPT_DISJOINT_MODE, &dj);
		optlist.add(DBOPT_TOPO_DIM, &three);
		optlist.add(DBOPT_MB_BLOCK_TYPE, &mesh_type);
		printf("Writing %i total sub-grids\n", n_total_domains);
		check_silo(DBPutMultimesh(db, "quadmesh", n_total_domains, references.data(), nullptr, optlist));
		if (opts().silo_ghost_zones) {
			write_hydro_ghost_multimesh(db, basename, node_locs, cycle, dtime);
		}
		std::fill(block_data.begin(), block_data.end(), DB_QUADVAR);
		char mmesh[] = "quadmesh";
		for (int f = 0; f < nfields; f++) {
			silo_options field_options(8);
			field_options.add(DBOPT_CYCLE, &cycle);
			field_options.add(DBOPT_TIME, &ftime);
			field_options.add(DBOPT_DTIME, &dtime);
			const bool is_hydro = grid::is_hydro_field(top_field_names[f]);
			if (is_hydro) {
				field_options.add(DBOPT_CONSERVED, &one);
				field_options.add(DBOPT_EXTENSIVE, &one);
			}
			field_options.add(DBOPT_EXTENTS_SIZE, &two);
			field_options.add(DBOPT_EXTENTS, nodes.extents[f].data());
			field_options.add(DBOPT_MMESH_NAME, mmesh);
			for (int i = 0; i < n_total_domains; i++) {
				auto &path = paths[i];
				path.replace(path.rfind('/') + 1, std::string::npos, top_field_names[f]);
				references[i] = path.c_str();
			}
			check_silo(DBPutMultivar(db, top_field_names[f].c_str(), n_total_domains, references.data(), block_data.data(), field_options));
		}
		write_silo_var<integer> fi;
		write_silo_var<real> fr;
		fi(db, "version", SILO_VERSION);
		fr(db, "code_to_g", snapshot.code_to_g);
		fr(db, "code_to_s", snapshot.code_to_s);
		fr(db, "code_to_cm", snapshot.code_to_cm);
		fi(db, "n_species", integer(opts().n_species));
		fi(db, "eos", integer(opts().eos));
		if (opts().eos == WD) {
			fr(db, "wd_eos_a", snapshot.eos_a);
			fr(db, "wd_eos_b", snapshot.eos_b);
			fr(db, "gravity_constant", snapshot.gravity_constant);
		}
		fi(db, "gravity", integer(opts().gravity));
		fi(db, "hydro", integer(opts().hydro));
		fr(db, "omega", snapshot.omega / snapshot.code_to_s);
		fr(db, "output_frequency", opts().output_dt);
		fi(db, "problem", integer(opts().problem));
		fi(db, "radiation", integer(opts().radiation));
		fr(db, "refinement_floor", snapshot.refinement_floor);
		fr(db, "cgs_time", dtime);
		fr(db, "rotational_time", snapshot.rotational_time);
		fr(db, "rotation_phase", snapshot.rotation_phase);
		fr(db, "xscale", snapshot.xscale);
		char hostname[HOST_NAME_LEN]{};
		gethostname(hostname, HOST_NAME_LEN);
		check_silo(DBWrite(db, "hostname", hostname, &HOST_NAME_LEN, 1, DB_CHAR));
		int nnodes = nodes.all.size();
		check_silo(DBWrite(db, "node_list", nodes.all.data(), &nnodes, 1, DB_LONG_LONG));
		check_silo(DBWrite(db, "node_positions", nodes.positions.data(), &nnodes, 1, db_type<integer>::d));
		int nspc = opts().n_species;
		check_silo(DBWrite(db, "X", opts().X.data(), &nspc, 1, db_type<real>::d));
		check_silo(DBWrite(db, "Z", opts().Z.data(), &nspc, 1, db_type<real>::d));
		check_silo(DBWrite(db, "atomic_mass", opts().atomic_mass.data(), &nspc, 1, db_type<real>::d));
		check_silo(DBWrite(db, "atomic_number", opts().atomic_number.data(), &nspc, 1, db_type<real>::d));
		fi(db, "node_count", integer(nnodes));
		fi(db, "leaf_count", integer(nodes.silo_leaves.size()));
		write_silo_var<integer>()(db, "timestamp", timestamp);
		write_silo_var<integer>()(db, "epoch", silo_epoch());
		write_silo_var<integer>()(db, "locality_count", localities.size());
		write_silo_var<integer>()(db, "thread_count", localities.size() * std::thread::hardware_concurrency());
		write_silo_var<integer>()(db, "step_count", nsteps);
		write_silo_var<integer>()(db, "time_elapsed", time_elapsed);
		write_silo_var<integer>()(db, "steps_elapsed", steps_elapsed);
//
//				// mesh adjacency information
//				int nleaves = node_locs.size();
//				std::vector<int> neighbor_count(nleaves, 0);
//				std::vector<std::vector<int>> neighbor_lists(nleaves);
//				std::vector<std::vector<int>> back_lists(nleaves);
//				std::vector<int> linear_neighbor_list;
//				std::vector<int> linear_back_list;
//				std::vector<std::vector<int*>> connections(nleaves);
//				std::vector<int*> linear_connections;
//				std::vector<std::vector<int>> tmp;
//				tmp.reserve(nleaves);
//				for (int n = 0; n < nleaves; n++) {
//					for (int m = n + 1; m < nleaves; m++) {
//						range_type rn, rm, i;
//						rn = node_locs[n].second.abs_range();
//						rm = node_locs[m].second.abs_range();
//						i = intersection(rn, rm);
//						if (i[0].first != -1) {
//							neighbor_count[n]++;
//							neighbor_count[m]++;
//							back_lists[m].push_back(neighbor_lists[n].size());
//							back_lists[n].push_back(neighbor_lists[m].size());
//							neighbor_lists[m].push_back(n); //
//							neighbor_lists[n].push_back(m);
//							std::vector<int> adj1(15);
//							std::vector<int> adj2(15);
//							for (int d = 0; d < NDIM; d++) {
//								int d0 = NDIM - d - 1;
//								adj1[2 * d + 0] = rn[d].first;
//								adj1[2 * d + 1] = rn[d].second;
//								adj1[2 * d + 6] = i[d].first;
//								adj1[2 * d + 7] = i[d].second;
//								adj1[12 + d] = d + 1;
//								adj2[2 * d + 0] = rm[d].first;
//								adj2[2 * d + 1] = rm[d].second;
//								adj2[2 * d + 6] = i[d].first;
//								adj2[2 * d + 7] = i[d].second;
//								adj2[12 + d] = d + 1;
//							}
//							tmp.push_back(std::move(adj1));
//							tmp.push_back(std::move(adj2));
//							connections[n].push_back(tmp[tmp.size() - 2].data());
//							connections[m].push_back(tmp[tmp.size() - 1].data());
//						}
//					}
//				}
//				linear_neighbor_list.reserve(nleaves);
//				linear_back_list.reserve(nleaves);
//				linear_connections.reserve(nleaves);
//				for (int n = 0; n < nleaves; n++) {
//					for (int m = 0; m < neighbor_count[n]; m++) {
//						linear_neighbor_list.push_back(neighbor_lists[n][m]);
//						linear_back_list.push_back(back_lists[n][m]);
//						linear_connections.push_back(connections[n][m]);
//					}
//				}
//				std::vector<int> fifteen(linear_connections.size(), 15);
//				std::vector<int> mesh_types(nleaves, mesh_type);
//				int isTimeVarying = 1;
//				int n = 1;
//				DBWrite(db, "ConnectivityIsTimeVarying", &isTimeVarying, &n, 1, DB_INT);
//				DBMkDir(db, "Decomposition");
//				DBSetDir(db, "Decomposition");
//				DBPutMultimeshadj(db, "Domain_Decomposition", nleaves, mesh_types.data(), neighbor_count.data(), linear_neighbor_list.data(), linear_back_list.data(),
//						fifteen.data(), linear_connections.data(), nullptr, nullptr, nullptr);
//				DBWrite(db, "NumDomains", &nleaves, &one, 1, DB_INT);

		// Expressions

		check_silo(DBSetDir(db, "/"));
		std::vector<char*> names;
		std::vector<char*> defs;
		std::vector<int> types;
		const auto &exps1 = snapshot.scalar_expressions;
		auto exps2 = grid::get_vector_expressions();
//				decltype(exps1) exps;
		types.reserve(exps1.size() + exps2.size());
		names.reserve(exps1.size() + exps2.size());
		defs.reserve(exps1.size() + exps2.size());
//				for( auto& e : exps1 ) {
//					exps.push_back(std::move(e));
//				}
//				for( auto& e : exps2 ) {
//					exps.push_back(std::move(e));
//				}
		for (integer i = 0; i < exps1.size(); i++) {
			types.push_back(DB_VARTYPE_SCALAR);
			names.push_back(const_cast<char*>(exps1[i].first.c_str()));
			defs.push_back(const_cast<char*>(exps1[i].second.c_str()));
		}
		for (integer i = 0; i < exps2.size(); i++) {
			types.push_back(DB_VARTYPE_VECTOR);
			names.push_back(const_cast<char*>(exps2[i].first.c_str()));
			defs.push_back(const_cast<char*>(exps2[i].second.c_str()));
		}
//				FILE* fp = fopen( "expressions.dat", "at");
		for (int i = 0; i < names.size(); i++) {
			//	fprintf( fp, "%s %i %s\n", names[i], types[i], defs[i]);
		}
//				fprintf( fp, "%e %e\n", physcon().mh, opts().code_to_g);
//				fclose(fp);
		check_silo(DBPutDefvars(db, "expressions", types.size(), names.data(), types.data(), defs.data(), nullptr));
		check_silo(DBClose(file.release()));
	}).get();
	printf("Closing output stage 4 on locality %i\n", hpx::get_locality_id());
}

void output_all(node_server *root_ptr, std::string fname, int cycle, bool block) {
	timings::scope ts(root_ptr->timings_, timings::time_io);

	printf("Writing %s.silo\n", fname.c_str());
	const auto tstart = time(NULL);

	if (opts().disable_output) {
		printf("Skipping SILO output\n");
		return;
	}

	std::string dir = output_path(fname) + ".data";
	hpx::threads::run_as_os_thread([&]() {
		auto rc = mkdir(dir.c_str(), S_IRWXU | S_IRWXG | S_IROTH | S_IXOTH);
		if (rc != 0 && errno != EEXIST) {
			throw std::runtime_error("Could not create SILO directory " + dir + ": " + std::strerror(errno));
		}
	}).get();

	static hpx::future<void> barrier(hpx::make_ready_future<void>());
	GET(barrier);
	output_metadata snapshot(*root_ptr);
	nsteps = root_ptr->get_step_num();
	timestamp = time(nullptr);
	steps_elapsed = nsteps - start_step;
	time_elapsed = time(nullptr) - start_time;
	start_time = timestamp;
	start_step = nsteps;
	std::vector<hpx::future<void>> futs1;
	for (auto &id : localities) {
		futs1.push_back(hpx::async<output_stage1_action>(hpx::launch::async_policy(hpx::threads::thread_priority::boost), id));
	}
	for (auto &f : futs1) {
		GET(f);
	}

	std::vector<hpx::future<node_list_t>> id_futs;
	for (auto &id : localities) {
		id_futs.push_back(hpx::async<output_stage2_action>(hpx::launch::async_policy(hpx::threads::thread_priority::boost), id));
	}
	auto &nodes = snapshot.nodes;
	int id = 0;
	for (auto &f : id_futs) {
//		printf( "---%i\n", id) ;
		const int gn = ((id + 1) * opts().silo_num_groups - 1) / localities.size();
		node_list_t this_list = GET(f);
		const int leaf_cnt = this_list.silo_leaves.size();
		nodes.group_num.insert(nodes.group_num.end(), leaf_cnt, gn);
		nodes.silo_leaves.insert(nodes.silo_leaves.end(), this_list.silo_leaves.begin(), this_list.silo_leaves.end());
		nodes.all.insert(nodes.all.end(), this_list.all.begin(), this_list.all.end());
		nodes.positions.insert(nodes.positions.end(), this_list.positions.begin(), this_list.positions.end());
		nodes.extents.resize(this_list.extents.size());
		for (int f = 0; f < this_list.extents.size(); f++) {
			nodes.extents[f].insert(nodes.extents[f].end(), this_list.extents[f].begin(), this_list.extents[f].end());
		}
		id++;
	}
	const auto ng = opts().silo_num_groups;

	std::vector<hpx::future<void>> futs;
	for (int i = 0; i < ng; i++) {
		int gb = (i * localities.size()) / ng;
		int ge = ((i + 1) * localities.size()) / ng;
		futs.push_back(hpx::async < output_stage3_action > (hpx::launch::async_policy(hpx::threads::thread_priority::boost), localities[gb], fname, cycle, i, gb, ge, snapshot.cgs_time));
	}

	barrier = hpx::async(hpx::launch::async_policy(hpx::threads::thread_priority::boost), [tstart, fname, cycle, snapshot = std::move(snapshot)](std::vector<hpx::future<void>> &&futs) mutable {
		for (auto &f : futs) {
			GET(f);
		}
		output_stage4(fname, cycle, snapshot);
		const auto tstop = time(NULL);
		printf("Write took %li seconds\n", tstop - tstart);
	}, std::move(futs));

//	block = true;
	if (block) {
		GET(barrier);
		barrier = hpx::make_ready_future<void>();
	}

}
#endif

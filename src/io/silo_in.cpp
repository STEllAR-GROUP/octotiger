/*
 * silo.cpp
 *
 *  Created on: Oct 16, 2018
 *      Author: dmarce1
 */

#include <hpx/config/compiler_specific.hpp>
#if !defined(HPX_COMPUTE_DEVICE_CODE)

//101 - fixed units bug in momentum
#include "octotiger/io/silo.hpp"
#include "octotiger/io/pan_model.hpp"
#include "octotiger/io/pan_fv_state.hpp"
#include "octotiger/node_server.hpp"
#include "octotiger/options.hpp"
#include "octotiger/physcon.hpp"
#include "octotiger/util.hpp"

#include "octotiger/node_registry.hpp"

#include <hpx/collectives/broadcast.hpp>
#include <hpx/io_service/io_service_pool.hpp>

#include <array>
#include <filesystem>
#include <future>
#include <mutex>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>

static int version_;

static const auto &localities = options::all_localities;

static std::mutex silo_mtx_;

#include <hpx/include/threads.hpp>
#include <hpx/include/run_as.hpp>

template<class T>
struct read_silo_var {
	T operator()(DBfile *db, const char *name) const {
		int one = 1;
		T var;
		if (DBReadVar(db, name, &var) != 0) {
			std::cout << "Unable to read " << name << " \n";
		}
		return var;
	}
};

struct node_entry_t {
	bool load;
	integer position;
	integer locality_id;
	std::string filename;
	template<class Arc>
	void serialize(Arc &arc, unsigned) {
		arc & load;
		arc & position;
		arc & locality_id;
		arc & filename;
	}
};

using dir_map_type = std::unordered_map<node_location::node_id, node_entry_t>;

static time_t start_time = time(nullptr);
static integer start_step = 0;
static int timestamp;
static int steps_elapsed;
static DBfile *db_;
static bool import_fv_initial;
static bool has_pan_tau_modes;
static dir_map_type node_dir_;

#define SILO_TEST(i) \
	if( i != 0 ) printf( "SILO call failed at %i\n", __LINE__ );

void load_options_from_silo(std::string fname, DBfile *existing_db, bool read_gravity, bool read_boundary_degree,
	bool read_multigrid_order, bool read_hydro_reconstruction, bool read_pan_equilibrium_initial, bool read_pan_oe, std::array<bool,11> read_pan_grid,
	bool read_output_dt) {
	const auto func = [&]() {
		const std::unique_ptr<DBfile, decltype(&DBClose)> opened_db(
			existing_db ? nullptr : DBOpenReal(fname.c_str(), DB_UNKNOWN, DB_READ), &DBClose);
		auto *db = existing_db ? existing_db : opened_db.get();
		if (db != nullptr) {

			for (const char *option : {"angmom", "correct_am_hydro"}) {
				if (!DBInqVarExists(db, option)) {
					continue;
				}
				unsigned long long value = 0;
				const int type = DBGetVarType(db, option);
				if ((type != DB_CHAR && type != DB_SHORT && type != DB_INT &&
					type != DB_LONG && type != DB_LONG_LONG) || DBGetVarLength(db, option) != 1 ||
					DBReadVar(db, option, &value) != 0 || value != 0) {
					throw std::runtime_error(std::string("Restart requires ") + option + "=off in " + fname);
				}
			}
			read_silo_var<integer> ri;
			read_silo_var<real> rr;
			integer version = ri(db, "version");
			if (version > SILO_VERSION) {
				printf("WARNING: Attempting to load a version %i SILO file, maximum version allowed for this Octo-tiger is %i\n", int(version), SILO_VERSION);
			}
			if (version == 100) {
				printf("Reading version 100 SILO - correcting momentum units\n");
			}
			version_ = version;
			opts().code_to_g = rr(db, "code_to_g");
			opts().code_to_s = rr(db, "code_to_s");
			opts().code_to_cm = rr(db, "code_to_cm");
			opts().n_species = ri(db, "n_species");
			opts().eos = eos_type(ri(db, "eos"));
			if (read_gravity) {
				opts().gravity = ri(db, "gravity");
				const auto backend = DBInqVarExists(db, "gravity_backend") ?
					ri(db, "gravity_backend") : integer(gravity_solver::fmm);
				if (backend != integer(gravity_solver::fmm) && backend != integer(gravity_solver::multigrid) &&
					backend != integer(gravity_solver::hanawa_mullen)) {
					throw std::runtime_error("Unsupported gravity backend in " + fname);
				}
				opts().gravity_backend = static_cast<gravity_solver>(backend);
			}
			if (read_boundary_degree) {
				constexpr char key[] = "boundary_multipole_degree";
				int degree = octotiger::multigrid::default_boundary_multipole_degree;
				if (DBInqVarExists(db, key) && (DBGetVarType(db, key) != DB_INT ||
					DBGetVarLength(db, key) != 1 || DBReadVar(db, key, &degree) != 0 ||
					degree < 0 || degree > octotiger::multigrid::max_boundary_multipole_degree)) {
					throw std::runtime_error("Invalid boundary_multipole_degree in " + fname);
				}
				opts().boundary_multipole_degree = degree;
			}
			opts().hydro = ri(db, "hydro");
			if (read_hydro_reconstruction) {
				constexpr char key[] = "hydro_reconstruction";
				integer scheme = hydro_scheme::legacy;
				if (DBInqVarExists(db, key)) {
					// The HDF5 driver can report a stored DB_LONG_LONG as DB_LONG on LP64.
					const auto type = DBGetVarType(db, key);
					const bool valid_type = type == db_type<integer>::d ||
						(type == DB_LONG && sizeof(long) == sizeof(integer));
					if (!valid_type || DBGetVarLength(db, key) != 1 || DBReadVar(db, key, &scheme) != 0 ||
						(scheme != hydro_scheme::legacy && scheme != hydro_scheme::ppm4 &&
						 scheme != hydro_scheme::ppm4_ssprk104 && scheme != hydro_scheme::pan_dg))
						throw std::runtime_error("Invalid hydro reconstruction in " + fname);
				}
				opts().hydro_reconstruction = static_cast<hydro_scheme::reconstruction>(scheme);
			}
			auto read_switch = [&](const char* key, int value) {
				if (DBInqVarExists(db, key) && (DBGetVarType(db, key) != DB_INT ||
					DBGetVarLength(db, key) != 1 || DBReadVar(db, key, &value) != 0 || (value != 0 && value != 1)))
					throw std::runtime_error(std::string("Invalid ") + key + " in " + fname);
				return value != 0;
			};
			if (read_pan_equilibrium_initial) opts().pan_equilibrium_initial = read_switch("pan_equilibrium_initial", 0);
			if (read_pan_oe) opts().pan_oe = read_switch("pan_oe", 1);
			if (read_multigrid_order) {
				constexpr char key[] = "multigrid_order";
				int order = 2;
				if (DBInqVarExists(db, key) && (DBGetVarType(db, key) != DB_INT ||
					DBGetVarLength(db, key) != 1 || DBReadVar(db, key, &order) != 0 ||
					(order != 2 && order != 4)))
					throw std::runtime_error("Invalid multigrid_order in " + fname);
				opts().multigrid_order = order;
			}
			opts().omega = rr(db, "omega") * opts().code_to_s;
			if (read_output_dt) opts().output_dt = rr(db, "output_frequency");
			opts().problem = problem_type(ri(db, "problem"));
			if (opts().use_pan_dg() && DBInqVarExists(db,"pan_equilibrium_initial")) {
                // Earlier Pan checkpoints used reflecting, uniform meshes exclusively.
                if (read_pan_grid[8]) opts().pan_dual_energy=read_switch("pan_dual_energy",1);
                auto read_threshold=[&](int flag,const char* name,real& value) {
                    if (read_pan_grid[flag] && DBInqVarExists(db,name) &&
                            (DBGetVarType(db,name)!=DB_DOUBLE || DBGetVarLength(db,name)!=1 ||
                                DBReadVar(db,name,&value)!=0))
                        throw std::runtime_error(std::string("Invalid Pan checkpoint threshold ")+name);
                };
                read_threshold(9,"dual_energy_sw1",opts().dual_energy_sw1);
                read_threshold(10,"dual_energy_sw2",opts().dual_energy_sw2);
                if (read_pan_grid[0]) opts().unigrid=read_switch("pan_unigrid",1);
                if (read_pan_grid[1]) opts().reflect_bc=read_switch("pan_reflect_bc",1);
                if (read_pan_grid[2]) opts().star_cell_average=read_switch("pan_star_cell_average",0);
                if (read_pan_grid[3]) opts().star_fixed_refinement=read_switch("pan_star_fixed_refinement",0);
                using namespace octotiger::pan_dg;
                auto restore=[&](int slot,const char* key,auto& setting,int maximum) {
                    if (!read_pan_grid[slot] || !DBInqVarExists(db,key)) return;
                    int value;
                    if (DBGetVarType(db,key)!=DB_INT || DBGetVarLength(db,key)!=1 ||
                        DBReadVar(db,key,&value)!=0 || value<0 || value>maximum)
                        throw std::runtime_error(std::string("Invalid Pan checkpoint option ")+key);
                    setting=static_cast<std::decay_t<decltype(setting)>>(value);
                };
                if (read_pan_grid[5]) opts().pan_limiter=opts().pan_oe ? modal_limiter::oe : modal_limiter::none;
                restore(4,"pan_integrator",opts().pan_time_integrator,int(time_integrator::ader));
                restore(5,"pan_limiter",opts().pan_limiter,int(modal_limiter::linear));
                restore(6,"pan_nodes",opts().pan_nodes,int(node_rule::lobatto));
                restore(7,"pan_fallback",opts().pan_fallback,int(fv_fallback::always));
            }
            if (opts().use_pan_dg()) visit_pan_model(opts(), [&](const char* name,real& value) {
				if (DBInqVarExists(db,name) && (DBGetVarType(db,name)!=DB_DOUBLE ||
					DBGetVarLength(db,name)!=1 || DBReadVar(db,name,&value)!=0))
					throw std::runtime_error(std::string("Invalid Pan model parameter ") + name + " in " + fname);
			});
			opts().radiation = ri(db, "radiation");
			opts().refinement_floor = rr(db, "refinement_floor");
			opts().xscale = rr(db, "xscale");
			opts().atomic_number.resize(opts().n_species);
			opts().atomic_mass.resize(opts().n_species);
			opts().X.resize(opts().n_species);
			opts().Z.resize(opts().n_species);
			SILO_TEST(DBReadVar(db, "atomic_number", opts().atomic_number.data()));
			SILO_TEST(DBReadVar(db, "atomic_mass", opts().atomic_mass.data()));
			SILO_TEST(DBReadVar(db, "X", opts().X.data()));
			SILO_TEST(DBReadVar(db, "Z", opts().Z.data()));
		} else {
			throw std::runtime_error("Could not load " + fname);
		}
	};
	if (existing_db == nullptr) {
		GET(hpx::threads::run_as_os_thread(func));
	} else {
		func();
	}
	grid::set_omega(opts().omega, false);
	set_units(1. / opts().code_to_g, 1. / opts().code_to_cm, 1. / opts().code_to_s, 1); /**/

}

void load_open(std::string fname, dir_map_type map) {
//	printf("LOAD OPENED on proc %i\n", hpx::get_locality_id());
	// The root already resolved checkpoint, config, and command-line overrides.
	load_options_from_silo(fname, db_, false, false, false, false, false, false, {}, false);
	hpx::threads::run_as_os_thread([&]() {
		db_ = DBOpenReal(fname.c_str(), DB_UNKNOWN, DB_READ);
		read_silo_var<real> rr;
		silo_output_time() = rr(db_, "cgs_time"); /**/
		silo_output_rotation_time() = 2 * M_PI * rr(db_, "rotational_time"); /**/
//		printf("rotational_time = %e\n", silo_output_rotation_time());
		silo_output_time() /= opts().code_to_s;
		import_fv_initial = false;
		has_pan_tau_modes = DBInqVarExists(db_,"pan_dg_tau_modes");
		if (has_pan_tau_modes) {
			int modes=0;
			if (DBGetVarType(db_,"pan_dg_tau_modes")!=DB_INT || DBGetVarLength(db_,"pan_dg_tau_modes")!=1 ||
				DBReadVar(db_,"pan_dg_tau_modes",&modes)!=0 || modes!=octotiger::pan_dg::modes)
				throw std::runtime_error("Invalid Pan DG tracer shape in "+fname);
		}
		if (opts().use_pan_dg()) {
			const auto scheme = DBInqVarExists(db_, "hydro_reconstruction") ?
				read_silo_var<integer>{}(db_, "hydro_reconstruction") : integer(hydro_scheme::legacy);
			if (scheme != hydro_scheme::pan_dg) {
				if (silo_output_time() != 0 || opts().problem != STAR)
					throw std::runtime_error("Pan DG can import finite-volume data only from a zero-time STAR checkpoint");
				import_fv_initial = true;
			}
		}
		node_dir_ = std::move(map);
	//	printf("%e\n", silo_output_time());
//		sleep(100);
	}).get();
}

void load_close() {
	DBClose(db_);
}

HPX_PLAIN_ACTION(load_close, load_close_action);
HPX_PLAIN_ACTION(load_open, load_open_action);

node_server::node_server(const node_location &loc) :
		my_location(loc) {
	initialize(0.0, 0.0);
	reconstruct_tree();
}

void node_server::reconstruct_tree() {
	const auto &entry = node_dir_.at(my_location.to_id());
	is_refined = !entry.load;
	if (is_refined) {
		std::array<hpx::future<hpx::id_type>, NCHILD> pending;
		for (int ci = 0; ci < NCHILD; ++ci) {
			const auto child = my_location.get_child(ci);
			const auto owner = node_dir_.at(child.to_id()).locality_id;
			pending[ci] = hpx::new_<node_server>(localities[owner], child);
		}
		for (int ci = 0; ci < NCHILD; ++ci) {
			children[ci] = std::move(pending[ci]);
		}
	} else {
		silo_load_t load;
		static const auto hydro_names = grid::get_hydro_field_names();
		static const auto radiation_names = opts().radiation ? rad_grid::get_field_names() : std::vector<std::string>{};
		load.vars.reserve(hydro_names.size() + radiation_names.size());
		load.outflows.reserve(hydro_names.size());
		hpx::threads::run_as_os_thread([&]() {
			static std::mutex mtx;
			std::lock_guard<std::mutex> lock(mtx);
			const auto &this_file = entry.filename;
			DBfile *db = DBOpenReal(this_file.c_str(), DB_UNKNOWN, DB_READ);
			if (db == NULL) {
				printf("Unable to open SILO file %s\n", this_file.c_str());
				abort();
			}
			const std::string suffix = oct_to_str(my_location.to_id());
			if (opts().use_pan_dg() && !import_fv_initial) {
				const auto path = suffix + "/pan_dg_state";
				int dims[3];
				if (!DBInqVarExists(db, path.c_str()) || DBGetVarType(db,path.c_str()) != DB_DOUBLE ||
					DBGetVarDims(db,path.c_str(),3,dims) != 3 ||
					dims[0] != INX*INX*INX || dims[1] != octotiger::pan_dg::modes || dims[2] != octotiger::pan_dg::fields ||
					DBReadVar(db,path.c_str(),grid_ptr->allocate_pan_state()) != 0) {
					DBClose(db);
					throw std::runtime_error("Invalid or missing Pan DG coefficients in " + this_file + ":" + path);
				}
				try {
					if (opts().use_pan_dual_energy() && has_pan_tau_modes) {
						const auto tracer_path=suffix+"/pan_dg_tau";
						int shape[2];
						if (!DBInqVarExists(db,tracer_path.c_str()) ||
							DBGetVarType(db,tracer_path.c_str())!=DB_DOUBLE ||
							DBGetVarDims(db,tracer_path.c_str(),2,shape)!=2 ||
							shape[0]!=INX*INX*INX || shape[1]!=octotiger::pan_dg::modes ||
							DBReadVar(db,tracer_path.c_str(),grid_ptr->pan_state()+grid::pan_hydro_size)!=0)
							throw std::runtime_error("Invalid or missing Pan DG entropy tracer in "+this_file+":"+tracer_path);
					}
					octotiger::pan_dg::read_fv_state(db,suffix,INX*INX*INX,grid_ptr->pan_subcells());
				} catch (...) {
					DBClose(db);
					throw;
				}
			}
			const auto read_field = [&](const std::string &name) {
				const auto path = suffix + "/" + name;
				auto *var = DBGetQuadvar(db, path.c_str());
				if (var == nullptr || var->datatype != DB_DOUBLE || var->nvals != 1 ||
					var->ndims != NDIM || var->dims[0] != INX || var->dims[1] != INX || var->dims[2] != INX) {
					fprintf(stderr, "Invalid restart field %s in %s\n", path.c_str(), this_file.c_str());
					abort();
				}
				load.nx = INX;
				const auto *data = static_cast<const real *>(var->vals[0]);
				load.vars.emplace_back(name, std::vector<real>(data, data + var->nels));
				DBFreeQuadvar(var);
				return path;
			};
			for (const auto &name : hydro_names) {
				const auto path = read_field(name);
				load.outflows.emplace_back(name, read_silo_var<real>()(db, outflow_name(path).c_str()));
			}
			for (const auto &name : radiation_names) {
				read_field(name);
			}
			DBClose(db);
		}).get();
		for (auto &var : load.vars) {
			grid_ptr->set(var.first, var.second.data(), version_);
		}
		for (auto &outflow : load.outflows) {
			grid_ptr->set_outflow(std::move(outflow));
		}
		grid_ptr->rho_from_species();
		if (opts().use_pan_dg() && opts().use_pan_dual_energy() && !import_fv_initial && !has_pan_tau_modes) {
			// Five-field Pan checkpoints published a cell-mean tau only.
			constexpr int cells=INX*INX*INX;
			double* tracer=grid_ptr->pan_state()+grid::pan_hydro_size;
			for (int i=0;i<INX;++i) for (int j=0;j<INX;++j) for (int k=0;k<INX;++k)
				tracer[(i*INX+j)*INX+k]=grid_ptr->get_field(tau_i)[hindex(i+H_BW,j+H_BW,k+H_BW)];
			std::fill_n(tracer+cells,(octotiger::pan_dg::modes-1)*cells,0.);
		}
	}
	current_time = silo_output_time();
	rotational_time = silo_output_rotation_time();
}

node_server::node_server(const node_location &loc, silo_load_t load) :
		my_location(loc) {
//	printf("Distributing %s on %i\n", loc.to_str().c_str(), int(hpx::get_locality_id()));
	const auto &localities = opts().all_localities;
	initialize(0.0, 0.0);
	step_num = gcycle = hcycle = rcycle = 0;
	int nc = 0;
	is_refined = false;
	for (auto &var : load.vars) {
		grid_ptr->set(var.first, var.second.data(), version_);
	}
	for (auto &outflow : load.outflows) {
		grid_ptr->set_outflow(std::move(outflow));
	}
	grid_ptr->rho_from_species();
	current_time = silo_output_time();
	rotational_time = silo_output_rotation_time();
	assert(nc == 0 || nc == NCHILD);
}

auto split_mesh_id(const std::string id) {
	std::pair<node_location::node_id, std::string> rc;
	int i = 0;
	for (i = 0; id[i] != ':'; i++) {
		rc.second.push_back(id[i]);
	}
	i += 2;
	std::string tmp;
	for (; i != id.size(); i++) {
		tmp.push_back(id[i]);
	}
	rc.first = std::strtoll(tmp.c_str(), nullptr, 8);
//	printf("%li %s\n", rc.first, rc.second.c_str());
	return rc;
}

void load_data_from_silo(std::string fname, std::shared_ptr<node_server> root_ptr, hpx::id_type root) {
	timings::scope ts(root_ptr->timings_, timings::time_io);
	printf( "Reading %s\n", fname.c_str());
	const auto tstart = time(NULL);

	const integer nprocs = opts().all_localities.size();
	static int sz = localities.size();
	DBfile *db = GET(hpx::threads::run_as_os_thread(DBOpenReal, fname.c_str(), DB_UNKNOWN, DB_READ));
	silo_epoch() = GET(hpx::threads::run_as_os_thread(read_silo_var<integer>(), db, "epoch"));
	silo_epoch()++;std
	::vector<node_location::node_id> node_list;
	std::vector<integer> positions;
	std::vector<hpx::future<void>> futs;
	int node_count;
	if (db != nullptr) {
		DBmultimesh *master_mesh = GET(hpx::threads::run_as_os_thread([&]() {
			return DBGetMultimesh(db, "quadmesh");
		}));
		const int chunk_size = std::ceil(real(master_mesh->nblocks) / real(sz));
		hpx::threads::run_as_os_thread([&]() {
			const read_silo_var<integer> ri;
			node_count = ri(db, "node_count");
			node_list.resize(node_count);
			positions.resize(node_count);
			DBReadVar(db, "node_list", node_list.data());
			DBReadVar(db, "node_positions", positions.data());
		}).get();
		GET(hpx::threads::run_as_os_thread(DBClose, db));
		std::map<node_location::node_id, std::string> load_locs;
		for (int i = 0; i < master_mesh->nblocks; i++) {
			load_locs.insert(split_mesh_id(master_mesh->meshnames[i]));
		}
		const auto directory = std::filesystem::path(fname).parent_path();
		for (int i = 0; i < node_list.size(); i++) {
			node_entry_t entry;
			entry.position = positions[i];
			const auto tmp = load_locs.find(node_list[i]);
			entry.load = bool(tmp != load_locs.end());
			entry.locality_id = positions[i] * nprocs / positions.size();
			if (entry.load) {
				entry.filename = (directory / tmp->second).string();
			} else {
				entry.filename = "";
			}
			node_dir_[node_list[i]] = entry;
		}
		auto this_dir = std::move(node_dir_);
		for (int i = 0; i < nprocs; i++) {
	//		printf("Sending LOAD OPEN to %i\n", i);
			futs.push_back(hpx::async < load_open_action > (opts().all_localities[i], fname, this_dir));
		}
		GET(hpx::threads::run_as_os_thread(DBFreeMultimesh, master_mesh));
		for (auto &f : futs) {
			GET(f);
		}
	} else {
		std::cout << "Could not load " << fname;
		throw;
	}
	root_ptr->reconstruct_tree();
	node_registry::clear();
	futs.clear();
	for (int i = 0; i < nprocs; i++) {
		futs.push_back(hpx::async < load_close_action > (opts().all_localities[i]));
	}
	for (auto &f : futs) {
		GET(f);
	}

	const auto tstop = time(NULL);
	printf( "Read took %li seconds\n", tstop - tstart);
}

silo_var_t::silo_var_t(const std::string &name, std::size_t nx) :
		name_(name), data_(nx * nx * nx) {
	range_.first = +std::numeric_limits<real>::max();
	range_.second = -std::numeric_limits<real>::max();
}

double&
silo_var_t::operator()(int i) {
	return data_[i];
}

double silo_var_t::operator()(int i) const {
	return data_[i];
}
#endif

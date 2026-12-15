/*
 * silo.cpp
 *
 *  Created on: Oct 16, 2018
 *      Author: dmarce1
 */

#include <hpx/config/compiler_specific.hpp>
#if !defined(HPX_COMPUTE_DEVICE_CODE)

#include "octotiger/io/silo.hpp"
#include "octotiger/node_registry.hpp"
#include "octotiger/node_server.hpp"
#include "octotiger/options.hpp"
#include "octotiger/physcon.hpp"
#include "octotiger/util.hpp"

#include <hpx/include/run_as.hpp>
#include <hpx/include/threads.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace {
using file_ptr = std::unique_ptr<DBfile, decltype(&DBClose)>;
using mesh_ptr = std::unique_ptr<DBmultimesh, decltype(&DBFreeMultimesh)>;
using var_ptr = std::unique_ptr<DBquadvar, decltype(&DBFreeQuadvar)>;

file_ptr open_silo(const std::string &filename) {
	file_ptr db(DBOpenReal(filename.c_str(), DB_UNKNOWN, DB_READ), DBClose);
	if (!db) {
		throw std::runtime_error("Cannot open SILO file " + filename);
	}
	return db;
}

mesh_ptr read_mesh(DBfile *db) {
	mesh_ptr mesh(DBGetMultimesh(db, "quadmesh"), DBFreeMultimesh);
	if (!mesh || mesh->nblocks < 1 || !mesh->meshnames || !mesh->meshnames[0]) {
		throw std::runtime_error("Missing SILO multimesh quadmesh");
	}
	return mesh;
}

// These arrays are filled in full by SILO or by the field packer.
template<class T>
std::unique_ptr<T[]> silo_buffer(std::size_t count) {
	std::unique_ptr<T[]> data(new T[count]);
#ifndef NDEBUG
	if constexpr (std::is_integral_v<T>) {
		std::fill_n(data.get(), count, static_cast<T>(-1));
	} else {
		std::fill_n(data.get(), count, std::numeric_limits<T>::signaling_NaN());
	}
#endif
	return data;
}

template<class T>
void read_values(DBfile *db, const char *name, T *data, integer count) {
	// HDF5 may report a stored long long as long on LP64 systems.
	const int type = DBGetVarType(db, name);
	const bool valid_type = std::is_same_v<T, real> ? type == DB_DOUBLE :
		(type == DB_LONG_LONG || (type == DB_LONG && sizeof(long) == sizeof(T)));
	if (!valid_type || DBGetVarLength(db, name) != count || DBReadVar(db, name, data) != 0) {
		throw std::runtime_error(std::string("Missing or incompatible SILO variable ") + name);
	}
}

template<class T>
T read_scalar(DBfile *db, const char *name) {
	T value;
	read_values(db, name, &value, 1);
	return value;
}

struct node_entry_t {
	integer locality_id;
	int file_index = -1;

	template<class Arc>
	void serialize(Arc &arc, unsigned) {
		arc & locality_id;
		arc & file_index;
	}
};

using dir_map_type = std::unordered_map<node_location::node_id, node_entry_t>;

int version_;
dir_map_type node_dir_;
std::vector<std::string> data_files_;
bool legacy_wd_cgs_;

void load_leaf(grid &target, const node_location &loc, const std::string &filename) {
	static const auto hydro_names = grid::get_hydro_field_names();
	static const auto radiation_names = rad_grid::get_field_names();
	const auto prefix = oct_to_str(loc.to_id()) + "/";
	// SILO is not thread-safe. Consume each field directly while its DBquadvar owns the buffer.
	static std::mutex mtx;
	std::lock_guard<std::mutex> lock(mtx);
	auto db = open_silo(filename);
	const auto read_field = [&](const std::string &name) {
		const auto path = prefix + name;
		var_ptr field(DBGetQuadvar(db.get(), path.c_str()), DBFreeQuadvar);
		if (!field || field->nvals < 1 || !field->vals || !field->vals[0]) {
			throw std::runtime_error("Missing SILO field " + path + " in " + filename);
		}
		if (field->ndims != NDIM || field->dims[0] != INX || field->dims[1] != INX ||
				field->dims[2] != INX || field->nels != INX * INX * INX) {
			throw std::runtime_error("Incompatible SILO block dimensions for " + path +
				" in " + filename + ", expected " + std::to_string(INX) + " zones per axis");
		}
		if (field->nvals != 1 || field->datatype != DB_DOUBLE || field->centering != DB_ZONECENT) {
			throw std::runtime_error("Incompatible SILO field " + path + " in " + filename);
		}
		target.set(name, static_cast<real *>(field->vals[0]), version_);
	};

	for (const auto &name : hydro_names) {
		if (name == "lx" || name == "ly" || name == "lz") {
			continue;
		}
		read_field(name);
		target.set_outflow({name, read_scalar<real>(db.get(), outflow_name(prefix + name).c_str())});
	}
	if (opts().radiation) {
		for (const auto &name : radiation_names) {
			read_field(name);
		}
	}
}

// Old radiation runs converted WD fields to CGS after SCF, but retained their
// old unit factors in the file. The embedded path survives master file renames.
bool legacy_wd_cgs(DBfile *db, int version) {
	if (version >= 113 || !opts().radiation || opts().eos != WD) {
		return false;
	}
	if (opts().problem == STAR) {
		return true;
	}
	if (opts().problem != DWD) {
		return false;
	}
	const std::string path = data_files_.empty() ? read_mesh(db)->meshnames[0] : data_files_.front();
	return std::filesystem::path(path.substr(0, path.find(":/"))).parent_path().filename()
		.string().rfind("X.scf.", 0) != 0;
}

void read_directory(DBfile *db, const std::filesystem::path &base_dir,
		dir_map_type &nodes, std::vector<std::string> &files) {
	const auto count = read_scalar<integer>(db, "node_count");
	auto mesh = read_mesh(db);
	// Every internal node contributes exactly NCHILD edges to the tree.
	if (count < 1 || count > std::numeric_limits<int>::max() ||
			count - 1 != (count - mesh->nblocks) * NCHILD) {
		throw std::runtime_error("Inconsistent SILO node and block counts");
	}
	const integer nprocs = options::all_localities.size();
	nodes.reserve(count);
	{
		auto ids = silo_buffer<node_location::node_id>(count);
		auto positions = silo_buffer<integer>(count);
		read_values(db, "node_list", ids.get(), count);
		read_values(db, "node_positions", positions.get(), count);
		for (integer i = 0; i < count; ++i) {
			if (positions[i] < 0 || positions[i] >= count ||
					!nodes.emplace(ids[i], node_entry_t{positions[i] * nprocs / count}).second) {
				throw std::runtime_error("Invalid SILO node directory");
			}
		}
	}
	// Share each path once per locality, even if many blocks use the same file.
	std::unordered_map<std::string_view, int> file_indices;
	for (int i = 0; i < mesh->nblocks; ++i) {
		const std::string_view ref(mesh->meshnames[i] ? mesh->meshnames[i] : "");
		const auto sep = ref.rfind(":/");
		if (sep == std::string_view::npos || sep == 0) {
			throw std::runtime_error("Invalid SILO mesh reference " + std::string(ref));
		}
		const auto object = ref.substr(sep + 2);
		node_location::node_id id;
		const auto result = std::from_chars(object.data(), object.data() + object.size(), id, 8);
		if (result.ec != std::errc{} || object.substr(result.ptr - object.data()) != "/quadmesh") {
			throw std::runtime_error("Invalid SILO block reference " + std::string(ref));
		}
		auto node = nodes.find(id);
		if (node == nodes.end() || node->second.file_index != -1) {
			throw std::runtime_error("Unexpected SILO block " + std::string(ref));
		}
		auto file = file_indices.try_emplace(ref.substr(0, sep), files.size());
		if (file.second) {
			files.push_back((base_dir / file.first->first).string());
		}
		node->second.file_index = file.first->second;
	}
}
} // namespace

void load_options_from_silo(std::string fname, DBfile *db) {
	const auto read_options = [](DBfile *db) {
		const auto ri = [db](const char *name) { return read_scalar<integer>(db, name); };
		const auto rr = [db](const char *name) { return read_scalar<real>(db, name); };
		version_ = ri("version");
		if (version_ > SILO_VERSION) {
			printf("WARNING: Attempting to load a version %i SILO file, maximum version allowed for this Octo-tiger is %i\n", version_, SILO_VERSION);
		}
		if (version_ == 100) {
			printf("Reading version 100 SILO - correcting momentum units\n");
		}
		opts().code_to_g = rr("code_to_g");
		opts().code_to_s = rr("code_to_s");
		opts().code_to_cm = rr("code_to_cm");
		opts().n_species = ri("n_species");
		opts().eos = eos_type(ri("eos"));
		opts().gravity = ri("gravity");
		opts().hydro = ri("hydro");
		opts().omega = rr("omega") * opts().code_to_s;
		opts().output_dt = rr("output_frequency");
		opts().problem = problem_type(ri("problem"));
		opts().radiation = ri("radiation");
		opts().refinement_floor = rr("refinement_floor");
		opts().xscale = rr("xscale");
		const auto n = opts().n_species;
		if (n <= 0 || DBGetVarLength(db, "atomic_number") != n) {
			throw std::runtime_error("Invalid SILO species count");
		}
		opts().atomic_number.resize(n);
		opts().atomic_mass.resize(n);
		opts().X.resize(n);
		opts().Z.resize(n);
		read_values(db, "atomic_number", opts().atomic_number.data(), n);
		read_values(db, "atomic_mass", opts().atomic_mass.data(), n);
		read_values(db, "X", opts().X.data(), n);
		read_values(db, "Z", opts().Z.data(), n);

		silo_output_time() = rr("cgs_time") / opts().code_to_s;
		if (DBInqVarExists(db, "rotation_phase")) {
			silo_output_rotation_time() = rr("rotation_phase");
		} else if (opts().problem == DWD) {
			silo_output_rotation_time() = 2 * M_PI * rr("rotational_time");
		} else {
			// Legacy non-DWD rotational_time was elapsed CGS time, not turns.
			silo_output_rotation_time() = silo_output_time() * (opts().omega == 0.0 ? 1.0 : opts().omega);
		}
		legacy_wd_cgs_ = legacy_wd_cgs(db, version_);
		if (legacy_wd_cgs_) {
			// Construct the mesh in cm. Keep the old unit factors until the
			// leaf reader has undone the extra factors applied by the writer.
			opts().xscale *= opts().code_to_cm;
		}
		set_units(1.0 / opts().code_to_g, 1.0 / opts().code_to_cm, 1.0 / opts().code_to_s, 1.0);
		if (opts().eos == WD && version_ >= 113) {
			// The unit scales alone cannot determine the EOS without gravity.
			physcon().A = rr("wd_eos_a");
			physcon().B = rr("wd_eos_b");
			physcon().G = rr("gravity_constant");
		}
	};
	if (db) {
		read_options(db);
	} else {
		hpx::threads::run_as_os_thread([&]() { read_options(open_silo(fname).get()); }).get();
	}
	grid::set_omega(opts().omega, false);
}

void load_open(std::string fname, dir_map_type nodes, std::vector<std::string> files) {
	node_dir_ = std::move(nodes);
	data_files_ = std::move(files);
	load_options_from_silo(fname);
}

void load_close() {
	dir_map_type().swap(node_dir_);
	std::vector<std::string>().swap(data_files_);
	if (legacy_wd_cgs_) {
		use_cgs_units();
	}
}

HPX_PLAIN_ACTION(load_close, load_close_action);
HPX_PLAIN_ACTION(load_open, load_open_action);

node_server::node_server(const node_location &loc) : my_location(loc) {
	initialize(0.0, 0.0);
	reconstruct_tree();
}

void node_server::reconstruct_tree() {
	set_time(silo_output_time(), silo_output_rotation_time());
	const auto entry = node_dir_.find(my_location.to_id());
	if (entry == node_dir_.end()) {
		throw std::runtime_error("Missing SILO node " + my_location.to_str());
	}
	is_refined = entry->second.file_index < 0;
	if (!is_refined) {
		const auto &filename = data_files_[entry->second.file_index];
		hpx::threads::run_as_os_thread([&]() { load_leaf(*grid_ptr, my_location, filename); }).get();
		grid_ptr->rho_from_species();
		return;
	}

	std::array<hpx::future<hpx::id_type>, NCHILD> pending;
	for (int ci = 0; ci < NCHILD; ++ci) {
		const auto loc = my_location.get_child(ci);
		const auto child = node_dir_.find(loc.to_id());
		if (child == node_dir_.end()) {
			hpx::wait_all(pending.begin(), pending.begin() + ci);
			throw std::runtime_error("Missing SILO child " + loc.to_str());
		}
		pending[ci] = hpx::new_<node_server>(options::all_localities[child->second.locality_id], loc);
	}
	// Wait for all siblings before propagating any exception from a leaf load.
	hpx::wait_all(pending);
	for (int ci = 0; ci < NCHILD; ++ci) {
		children[ci] = pending[ci].get();
	}
}

void load_data_from_silo(std::string fname, std::shared_ptr<node_server> root_ptr, hpx::id_type) {
	timings::scope ts(root_ptr->timings_, timings::time_io);
	printf("Reading %s\n", fname.c_str());
	const auto tstart = time(nullptr);
	const auto &localities = options::all_localities;
	const auto here = hpx::find_here();
	std::vector<hpx::future<void>> futs;
	futs.reserve(localities.size() - 1);
	{
		dir_map_type nodes;
		std::vector<std::string> files;
		hpx::threads::run_as_os_thread([&]() {
			auto db = open_silo(fname);
			silo_epoch() = read_scalar<integer>(db.get(), "epoch") + 1;
			read_directory(db.get(), std::filesystem::path(fname).parent_path(), nodes, files);
		}).get();
		for (const auto &id : localities) {
			if (id != here) {
				futs.push_back(hpx::async<load_open_action>(id, fname, nodes, files));
			}
		}
		for (auto &f : futs) {
			f.get();
		}
		load_open(fname, std::move(nodes), std::move(files));
	}
	root_ptr->reconstruct_tree();
	node_registry::clear();
	futs.clear();
	for (const auto &id : localities) {
		if (id != here) {
			futs.push_back(hpx::async<load_close_action>(id));
		}
	}
	load_close();
	for (auto &f : futs) {
		f.get();
	}
	printf("Read took %li seconds\n", time(nullptr) - tstart);
}

silo_var_t::silo_var_t(const std::string &name, std::size_t nx) :
		name_(name), size_(nx * nx * nx), data_(silo_buffer<real>(size_)) {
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

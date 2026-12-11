//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#ifndef SRC_SILO_HPP_
#define SRC_SILO_HPP_

#include "octotiger/config/export_definitions.hpp"
#include "octotiger/defs.hpp"
#include "octotiger/real.hpp"
#include "octotiger/node_location.hpp"

#include <hpx/include/naming.hpp>

#include <array>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>



#include <silo.h>


#define SILO_DRIVER DB_HDF5
#define SILO_VERSION 113


class node_server;

struct silo_var_t {
private:
	std::string name_;
	std::vector<real> data_;
	std::pair<real,real> range_;
public:
	void set_range(real val ) {
		range_.first = std::min(range_.first, val);
		range_.second = std::max(range_.second, val);
	}
	real min() const {
		return range_.first;
	}
	real max() const {
		return range_.second;
	}
	std::size_t size() const {
		return data_.size();
	}
	const char* name() const {
		return name_.c_str();
	}
	void* data() {
		return data_.data();
	}
	const void* data() const {
		return data_.data();
	}
	silo_var_t(const std::string& name, std::size_t = INX);
	~silo_var_t() = default;
	silo_var_t(silo_var_t&&) = default;
	silo_var_t& operator=(silo_var_t&&) = default;
	silo_var_t(const silo_var_t&) = delete;
	silo_var_t& operator=(const silo_var_t&) = delete;
	double& operator()(int i);
	double operator()(int i) const;
};


struct  silo_load_t {
	integer nx;
	std::vector<std::pair<std::string,std::vector<real>>> vars;
	std::vector<std::pair<std::string,real>> outflows;
	template<class Arc>
	void serialize(Arc& arc, unsigned) {
		arc & nx;
		arc & vars;
		arc & outflows;
	}
};



void output_all(node_server* root_ptr, std::string fname, int cycle, bool);

void load_options_from_silo(std::string fname, DBfile* = nullptr, bool read_gravity = true,
	bool read_boundary_degree = true, bool read_multigrid_order = true, bool read_hydro_reconstruction = true,
	bool read_pan_equilibrium_initial = true, bool read_pan_oe = true,
	std::array<bool,11> read_pan_grid = {true,true,true,true,true,true,true,true,true,true,true}, bool read_output_dt = true);

OCTOTIGER_EXPORT void load_data_from_silo(std::string fname, std::shared_ptr<node_server>, hpx::id_type);


template<class T>
struct db_type {
	static constexpr int d = DB_UNKNOWN;
};

template<>
struct db_type<integer> {
	static constexpr int d = DB_LONG_LONG;
};

template<>
struct db_type<real> {
	static constexpr int d = DB_DOUBLE;
};

template<>
struct db_type<char> {
	static constexpr int d = DB_CHAR;
};

template<>
struct db_type<std::int8_t> {
	static constexpr int d = DB_CHAR;
};


static inline std::string oct_to_str(node_location::node_id n) {
	return hpx::util::format("{:llo}", n);
}


static inline std::string outflow_name(const std::string& varname) {
	return varname + std::string("_outflow");
}



int& silo_epoch();
double& silo_output_time();
double& silo_output_rotation_time();


#endif /* SRC_SILO_HPP_ */

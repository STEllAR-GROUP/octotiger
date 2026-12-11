//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#ifndef GRID_HPP_
#define GRID_HPP_

#define SILO_UNITS

#include <functional>
#include <algorithm>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include <boost/container/vector.hpp>

#include <hpx/serialization/array.hpp>
#include <hpx/serialization/serialize.hpp>
#include <hpx/serialization/traits/is_bitwise_serializable.hpp>

#include "octotiger/config.hpp"
#include "octotiger/config/export_definitions.hpp"
#include "octotiger/defs.hpp"
#include "octotiger/diagnostics.hpp"
#include "octotiger/geometry.hpp"
#include "octotiger/interaction_types.hpp"
#include "octotiger/problem.hpp"
#include "octotiger/radiation/rad_grid.hpp"
#include "octotiger/real.hpp"
#include "octotiger/roe.hpp"
#include "octotiger/scf_data.hpp"
#include "octotiger/scf_geometry.hpp"
#include "octotiger/io/silo.hpp"
// #include "octotiger/simd_legacy.hpp"
#include "octotiger/space_vector.hpp"
//#include "octotiger/taylor.hpp"
#include "octotiger/unitiger/safe_real.hpp"
#include "octotiger/unitiger/pan_dg_numerics.hpp"
#include "octotiger/unitiger/pan_fv_checkpoint.hpp"

//#include "octotiger/unitiger/hydro.hpp"

class struct_eos;

class analytic_t {
public:
	std::vector<real> l1, l2, linf;
	integer nfields_;
	template<class Arc>
	void serialize(Arc &a, unsigned) {
		a & nfields_;
		if (opts().radiation) {
			l1.resize(nfields_ + NRF);
			l2.resize(nfields_ + NRF);
			linf.resize(nfields_ + NRF);
		} else {
			l1.resize(nfields_);
			l2.resize(nfields_);
			linf.resize(nfields_);
		}
		a & l1;
		a & l2;
		a & linf;
	}
	analytic_t() {
		nfields_ = 0;
	}
	analytic_t(integer nfields) {
		nfields_ = nfields;
		l1.resize(nfields_ + NRF);
		l2.resize(nfields_ + NRF);
		linf.resize(nfields_ + NRF);
		for (integer field = 0; field != nfields_; ++field) {
			l1[field] = 0.0;
			l2[field] = 0.0;
			linf[field] = 0.0;
		}
		if (opts().radiation) {
			for (integer field = nfields_; field != nfields_ + NRF; ++field) {
				l1[field] = 0.0;
				l2[field] = 0.0;
				linf[field] = 0.0;
			}
		}
	}
	analytic_t& operator+=(const analytic_t &other) {
		for (integer field = 0; field != nfields_; ++field) {
			l1[field] += other.l1[field];
			l2[field] += other.l2[field];
			linf[field] = std::max(linf[field], other.linf[field]);
		}
		if (opts().radiation) {
			for (integer field = nfields_; field != nfields_ + NRF; ++field) {
				l1[field] += other.l1[field];
				l2[field] += other.l2[field];
				linf[field] = std::max(linf[field], other.linf[field]);
			}
		}
		return *this;
	}
};

//HPX_IS_BITWISE_SERIALIZABLE(analytic_t);  commenting this line because it causes failures when futures return analytic_t type from one locality to another

struct line_of_centers_sample {
	real coordinate = 0.0;
	std::vector<real> fields;
	octotiger::scf::SamplePosition position;

	template<class Archive>
	void serialize(Archive &archive, unsigned) {
		archive & coordinate & fields & position;
	}
};

using line_of_centers_t = std::vector<line_of_centers_sample>;

void output_line_of_centers(FILE *fp, line_of_centers_t const &loc);

void line_of_centers_analyze(line_of_centers_t const &loc, real omega, real com, std::pair<real, real> &rho1_max,
		std::pair<real, real> &rho2_max, std::pair<real, real> &l1_phi, std::pair<real, real> &l2_phi,
		std::pair<real, real> &l3_phi, real &rho1_phi, real &rho2_phi);

using xpoint_type = real;
using zone_int_type = int;

template<int, int, class >
class hydro_computer;

class grid {
public:
	using xpoint = std::array<xpoint_type, NDIM>;
	struct node_point;
	OCTOTIGER_EXPORT static void set_min_level(integer l);
	OCTOTIGER_EXPORT static void set_max_level(integer l);
	OCTOTIGER_EXPORT static void set_fgamma(real fg) {
		fgamma = fg;
	}
	OCTOTIGER_EXPORT static void static_init();
	OCTOTIGER_EXPORT static real get_fgamma() {
		return fgamma;
	}
	using roche_type = char;
private:
	static std::unordered_map<std::string, int> str_to_index_hydro;
	static std::unordered_map<int, std::string> index_to_str_hydro;
	static std::unordered_map<std::string, int> str_to_index_gravity;
	static std::unordered_map<int, std::string> index_to_str_gravity;
	static real omega;
	static real fgamma;
	static integer min_level;
	static integer max_level;
	static hpx::spinlock omega_mtx;
	static OCTOTIGER_EXPORT real scaling_factor;
	static double idle_rate;
	hydro_computer<NDIM, INX, physics<NDIM>> hydro;
	std::shared_ptr<rad_grid> rad_grid_ptr;
	std::vector<roche_type> roche_lobe;
	std::vector<int> is_coarse;
	std::vector<int> has_coarse;
	std::vector<std::vector<real>> Ushad;
	std::vector<std::vector<safe_real>> U;
	std::vector<std::vector<safe_real>> U0;
	// Classical RK4's weighted stage increments, one interior field plus its outflow per component.
	std::unique_ptr<real[]> rk4_sum;
	std::vector<std::vector<safe_real>> dUdt;
	std::vector<hydro_state_t<std::vector<safe_real>>> F;
	std::vector<std::vector<safe_real>> X;
#if defined(__AVX2__) && defined(OCTOTIGER_LEGACY_VC)
	std::vector<v4sd> G;
#else
	std::vector<std::array<real,4>> G;
#endif
	std::shared_ptr<std::vector<multipole>> M_ptr;
	std::shared_ptr<std::vector<real>> mon_ptr;
	std::vector<expansion> L;
	std::vector<space_vector> L_c;
	boost::container::vector<real> dphi_dt;
	std::unique_ptr<double[]> hanawa_phi;
	std::unique_ptr<double[]> pan_modes;
	octotiger::pan_dg::pan_fv_checkpoint pan_fv;
#ifdef OCTOTIGER_HAVE_GRAV_PAR
	std::unique_ptr<hpx::spinlock> L_mtx;
#endif

//    std::shared_ptr<std::atomic<integer>> Muse_counter;
	bool is_root;
	bool is_leaf;
	real dx;
	std::array<real, NDIM> xmin;
	std::vector<real> U_out;
	std::vector<real> U_out0;
	std::vector<std::shared_ptr<std::vector<space_vector>>> com_ptr;
	static bool xpoint_eq(const xpoint &a, const xpoint &b);
	void compute_boundary_interactions_multipole_multipole(gsolve_type type,
			const std::vector<boundary_interaction_type>&, const gravity_boundary_type&);
	void compute_boundary_interactions_monopole_monopole(gsolve_type type, const std::vector<boundary_interaction_type>&,
			const gravity_boundary_type&);
	void compute_boundary_interactions_monopole_multipole(gsolve_type type,
			const std::vector<boundary_interaction_type>&, const gravity_boundary_type&);
	void compute_boundary_interactions_multipole_monopole(gsolve_type type,
			const std::vector<boundary_interaction_type>&, const gravity_boundary_type&);
public:
	static void set_idle_rate();
	static std::string hydro_units_name(const std::string&);
	static std::string gravity_units_name(const std::string&);
	std::vector<roche_type> get_roche_lobe() const;
	void rho_from_species();
	static bool is_hydro_field(const std::string&);
	static std::vector<std::string> get_field_names();
	static std::vector<std::string> get_hydro_field_names();

	std::vector<multipole>& get_M() {
		return *M_ptr;
	}

	std::vector<real>& get_mon() {
		return *mon_ptr;
	}

	std::vector<std::shared_ptr<std::vector<space_vector>>>& get_com_ptr() {
		return com_ptr;
	}

	std::vector<expansion>& get_L() {
		return L;
	}

	std::vector<space_vector>& get_L_c() {
		return L_c;
	}

	std::array<real, NDIM> get_xmin() {
		return xmin;
	}

	real get_dx() {
		return dx;
	}
	std::vector<std::vector<safe_real>>& get_X() {
		return X;
	}

	std::shared_ptr<rad_grid> get_rad_grid() {
		return rad_grid_ptr;
	}
	void rad_init();
	void change_units(real mass, real length, real time, real temp);
	static hpx::future<void> static_change_units(real mass, real length, real time, real temp);
	real get_dx() const {
		return dx;
	}
	static std::vector<std::pair<std::string, std::string>> get_scalar_expressions();
	static std::vector<std::pair<std::string, std::string>> get_vector_expressions();
	std::vector<safe_real>& get_field(integer f) {
		return U[f];
	}
	const std::vector<safe_real>& get_field(integer f) const {
		return U[f];
	}
	void set_field(std::vector<safe_real> &&data, integer f) {
		U[f] = std::move(data);
	}
	void set_field(const std::vector<safe_real> &data, integer f) {
		U[f] = data;
	}
	analytic_t compute_analytic(real);
	void compute_boundary_interactions(gsolve_type, const geo::direction&, bool is_monopole,
			const gravity_boundary_type&);
	static void set_scaling_factor(real f) {
		scaling_factor = f;
	}
	diagnostics_t diagnostics(const diagnostics_t &diags);
	static real get_scaling_factor() {
		return scaling_factor;
	}
	bool get_leaf() const {
		return is_leaf;
	}
	real get_density(integer i, integer j, integer k) const {
		return U[rho_i][hindex(i + H_BW, j + H_BW, k + H_BW)];
	}
	static constexpr integer hanawa_potential_index(integer i, integer j, integer k) {
		return ((i + 3) * (INX + 6) + j + 3) * (INX + 6) + k + 3;
	}
	const double* hanawa_potential() const { return hanawa_phi.get(); }
	static constexpr std::size_t pan_hydro_size =
		std::size_t(INX)*INX*INX*octotiger::pan_dg::fields*octotiger::pan_dg::modes;
	static std::size_t pan_state_size() {
		return pan_hydro_size + (opts().use_pan_dual_energy() ? pan_hydro_size/octotiger::pan_dg::fields : 0);
	}
	auto& pan_subcells() { return pan_fv; }
	const auto& pan_subcells() const { return pan_fv; }
	double* pan_state() { return pan_modes.get(); }
	const double* pan_state() const { return pan_modes.get(); }
	double* allocate_pan_state() {
		if (!pan_modes) {
			pan_modes.reset(new double[pan_state_size()]);
#ifndef NDEBUG
			std::fill_n(pan_modes.get(), pan_state_size(), std::numeric_limits<double>::signaling_NaN());
#endif
		}
		return pan_modes.get();
	}
	double* allocate_hanawa_potential() {
		if (!hanawa_phi) {
			constexpr integer count = (INX+6)*(INX+6)*(INX+6);
			hanawa_phi.reset(new double[count]);
#ifndef NDEBUG
			std::fill_n(hanawa_phi.get(), count, std::numeric_limits<double>::signaling_NaN());
#endif
		}
		return hanawa_phi.get();
	}
	real get_source(integer i, integer j, integer k) const {
		return get_density(i, j, k) * dx * dx * dx;
	}
	std::array<real, 4> get_gravity_cell(integer i, integer j, integer k) const {
		const auto& cell = G[gindex(i, j, k)];
		return {cell[phi_i], cell[gx_i], cell[gy_i], cell[gz_i]};
	}
	void set_gravity_cell(integer i, integer j, integer k, real phi,
			const std::array<double, 3>& acceleration, bool update_rho_phi = false) {
		auto& cell = G[gindex(i, j, k)];
		cell[phi_i] = phi;
		for (int dim = 0; dim < NDIM; ++dim) cell[gx_i + dim] = acceleration[dim];
		if (update_rho_phi) {
			const auto cell_index = hindex(i + H_BW, j + H_BW, k + H_BW);
			U[pot_i][cell_index] = U[rho_i][cell_index] * phi;
		}
	}
	//std::vector<real> const& get_outflows() const {
//		return U_out;
//	}
	std::vector<std::pair<std::string, real>> get_outflows() const;
	void set_outflows(std::vector<std::pair<std::string, real>> &&u);
	void set_outflow(std::pair<std::string, real> &&u);
	// Positive outward flux, integrated in space and time in grid energy units.
	void add_pan_outflow(const std::array<double,4>& flux) {
		U_out[rho_i] += flux[0];
		U_out[spc_i] += flux[0];
		for (int d = 0; d < 3; ++d) U_out[sx_i+d] += flux[1+d];
	}
	void add_energy_outflow(double outward_energy) { U_out[egas_i] += outward_energy; }
	void set_outflows(std::vector<real> &&u) {
		U_out = std::move(u);
	}
	std::vector<real> get_outflows_raw() {
		return U_out;
	}
	void set_root(bool flag = true) {
		is_root = flag;
	}
	bool get_root() {
		return is_root;
	}
	void set_leaf(bool flag = true) {
		if (is_leaf != flag) {
			is_leaf = flag;
		}
	}
	std::pair<real, real> amr_error() const;
	bool is_in_star(const std::pair<space_vector, space_vector> &axis, const std::pair<real, real> &l1, integer frac,
			integer index, real rho_cut) const;
	static void set_omega(real, bool bcast = true);
	static OCTOTIGER_EXPORT real& get_omega();
	line_of_centers_t line_of_centers(const std::pair<space_vector, space_vector> &line);
	void set_coordinates();
	std::vector<real> get_flux_check(const geo::face&);
	void set_flux_check(const std::vector<real>&, const geo::face&);
	void set_hydro_boundary(const std::vector<real>&, const geo::direction&, bool energy_only);
	std::vector<real> get_hydro_boundary(const geo::direction &face, bool energy_only);
	scf_data_t scf_params();
	real scf_update(real, real, real, real, real, real, real, struct_eos, struct_eos);
	std::pair<std::vector<real>, std::vector<real> > field_range() const;
	void velocity_inc(const space_vector& dv);
	void energy_adj();
	std::vector<real> get_restrict() const;
	std::vector<real> get_flux_restrict(const std::array<integer, NDIM> &lb, const std::array<integer, NDIM> &ub,
			const geo::dimension&) const;
	std::vector<real> get_prolong(const std::array<integer, NDIM> &lb, const std::array<integer, NDIM> &ub);
	void clear_amr();
	void set_hydro_amr_boundary(const std::vector<real>&, const geo::direction&, bool energy_only);
	void complete_hydro_amr_boundary(bool energy_only);
	std::vector<real> get_subset(const std::array<integer, NDIM> &lb, const std::array<integer, NDIM> &ub,
			bool energy_only);
	void set_prolong(const std::vector<real>&, std::vector<real>&&);
	void set_restrict(const std::vector<real>&, const geo::octant&);
	void set_flux_restrict(const std::vector<real>&, const std::array<integer, NDIM> &lb,
			const std::array<integer, NDIM> &ub, const geo::dimension&);
	space_vector center_of_mass() const;
	bool refine_me(integer lev, integer last_ngrids) const;
	void compute_dudt();
	void egas_to_etot();
	void etot_to_egas();
	void dual_energy_update();
	void solve_gravity(gsolve_type = RHO);
	multipole_pass_type compute_multipoles(gsolve_type, const multipole_pass_type* = nullptr);
	void compute_interactions(gsolve_type);
	void rho_mult(real f0, real f1);
	void rho_move(real x);
	expansion_pass_type compute_expansions(gsolve_type, const expansion_pass_type* = nullptr);
	expansion_pass_type compute_expansions_soa(gsolve_type, const expansion_pass_type* = nullptr);
	integer get_step() const;
	std::vector<real> conserved_sums(space_vector &com, space_vector &com_dot,
			const std::pair<space_vector, space_vector> &axis, const std::pair<real, real> &l1, integer frac,
			real rho_cut) const;
	std::pair<std::vector<real>, std::vector<real>> diagnostic_error() const;
	void diagnostics();
	real z_moments(const std::pair<space_vector, space_vector> &axis, const std::pair<real, real> &l1, integer frac,
			real rho_cut) const;
	std::vector<real> frac_volumes() const;
	real roche_volume(const std::pair<space_vector, space_vector> &axis, const std::pair<real, real> &l1, real,
			bool donor) const;
	std::vector<real> l_sums() const;
	std::vector<real> gforce_sum(bool torque) const;
	std::vector<real> conserved_outflows() const;
	grid(const init_func_type&, real dx, std::array<real, NDIM> xmin);
	grid(real dx, std::array<real, NDIM>);
	grid();
	~grid() {
	}
	grid(const grid&) = delete;
	grid(grid&&) = default;
	grid& operator=(const grid&) = delete;
	grid& operator=(grid&&) = default;
#ifdef FIND_AXIS_V2
	std::array<std::pair<real, space_vector>,2> find_core_max() const;
#else
	static space_vector principal_axis(real second_moments[NDIM][NDIM]);
	std::pair<space_vector, space_vector> find_axis() const;
#endif
	space_vector get_cell_center(integer i, integer j, integer k);
	gravity_boundary_type get_gravity_boundary(const geo::direction &dir, bool is_local);
	neighbor_gravity_type fill_received_array(neighbor_gravity_type raw_input);

	const std::vector<boundary_interaction_type>& get_ilist_n_bnd(const geo::direction &dir);
	void allocate();
	void store();
	void restore();
	timestep_t compute_fluxes();
	real compute_positivity_speed_limit() const;
	void compute_sources(real t, real);
	using hanawa_mass_halo = std::array<std::vector<double>, NFACE>;
	std::vector<double> hanawa_mass_plane(int face) const;
	void add_hanawa_sources(const hanawa_mass_halo&);
#ifdef OCTOTIGER_HAVE_CUDA
	void add_hanawa_sources_cuda(const hanawa_mass_halo&);
#endif
	void set_physical_boundaries(const geo::face&, real t);
	void next_u(integer rk, real t, real dt);
	template<class Archive>
	void load(Archive &arc, const unsigned);
	static real convert_gravity_units(int);
	static real convert_hydro_units(int);

	template<class Archive>
	void save(Archive &arc, const unsigned) const;HPX_SERIALIZATION_SPLIT_MEMBER()
	;
	std::pair<real, real> virial() const;

	std::vector<silo_var_t> var_data() const;
	std::vector<silo_var_t> hydro_ghost_data() const;
	void set(const std::string name, real *data, int);
	friend class node_server;
};

struct grid::node_point {
	xpoint pt;
	integer index;
	template<class Arc>
	void serialize(Arc &arc, unsigned) {
		arc & pt;
		arc & index;
	}
	bool operator==(const grid::node_point &other) const;
	bool operator<(const grid::node_point &other) const;
};

namespace hpx {
namespace traits {
template<>
struct is_bitwise_serializable<grid::node_point> : std::true_type {
};
}
}

void scf_binary_init();

template<class Archive>
void grid::load(Archive &arc, const unsigned) {
	arc >> roche_lobe;
	arc >> is_leaf;
	arc >> is_root;
	arc >> dx;
	arc >> xmin;
	allocate();
	arc >> U;
	if (rad_grid_ptr != nullptr) {
		arc >> *rad_grid_ptr;
		rad_grid_ptr->set_dx(dx);
	}
	for (integer i = 0; i != INX * INX * INX; ++i) {
#if defined(HPX_HAVE_DATAPAR)
		arc >> G[i];
#else
		arc >> G[i][0];
		arc >> G[i][1];
		arc >> G[i][2];
		arc >> G[i][3];
#endif
	}
	arc >> U_out;
	if (opts().use_pan_dg()) {
		bool has_modes;
		arc >> has_modes;
		if (has_modes) arc >> hpx::serialization::make_array(allocate_pan_state(), pan_state_size());
		else pan_modes.reset();
		std::size_t fv_cells;
		arc >> fv_cells;
		if (fv_cells>INX*INX*INX) throw std::runtime_error("Invalid Pan FV migration count");
		int fv_fields = octotiger::pan_dg::fields;
		if (fv_cells) arc >> fv_fields;
		pan_fv.resize(fv_cells,fv_fields);
		if (fv_cells) {
			arc >> hpx::serialization::make_array(pan_fv.selected.data(),fv_cells);
			arc >> hpx::serialization::make_array(pan_fv.values.get(),fv_cells*pan_fv.width());
		}
	}
}

template<class Archive>
void grid::save(Archive &arc, const unsigned) const {
	arc << roche_lobe;
	arc << is_leaf;
	arc << is_root;
	arc << dx;
	arc << xmin;
	arc << U;
	if (rad_grid_ptr != nullptr) {
		arc << *rad_grid_ptr;
	}
	for (integer i = 0; i != INX * INX * INX; ++i) {
#if defined(HPX_HAVE_DATAPAR)
		arc << G[i];
#else
		arc << G[i][0];
		arc << G[i][1];
		arc << G[i][2];
		arc << G[i][3];
#endif
	}
	arc << U_out;
	if (opts().use_pan_dg()) {
		const bool has_modes = bool(pan_modes);
		arc << has_modes;
		if (has_modes) arc << hpx::serialization::make_array(pan_modes.get(), pan_state_size());
		const auto fv_cells=pan_fv.selected.size();
		arc << fv_cells;
		if (fv_cells) {
			arc << pan_fv.field_count;
			arc << hpx::serialization::make_array(pan_fv.selected.data(),fv_cells);
			arc << hpx::serialization::make_array(pan_fv.values.get(),fv_cells*pan_fv.width());
		}
	}
}

#endif /* GRID_HPP_ */

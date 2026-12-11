//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#ifndef OPTIONS_HPP_
#define OPTIONS_HPP_

#include "octotiger/config/export_definitions.hpp"
#include "octotiger/defs.hpp"
#include "octotiger/gravity/multigrid_options.hpp"
#include "octotiger/interaction_types.hpp"
#include "octotiger/options_enum.hpp"
#include "octotiger/real.hpp"
#include "octotiger/unitiger/ssprk104.hpp"
#include "octotiger/unitiger/pan_dg_config.hpp"

#include <hpx/include/naming.hpp>

#include <cstddef>
#include <string>
#include <vector>

/* Must look like this - no spaces
 COMMAND_LINE_ENUM(problem_type,DWD,SOD,BLAST,NONE,SOLID_SPHERE,STAR,MOVING_STAR,RADIATION_TEST,ROTATING_STAR,MARSHAK,AMR_TEST);

 COMMAND_LINE_ENUM(eos_type,IDEAL,WD);
 */

COMMAND_LINE_ENUM(problem_type, DWD, SOD, BLAST, NONE, SOLID_SPHERE, STAR, MOVING_STAR, RADIATION_TEST, ROTATING_STAR, MARSHAK, AMR_TEST, ADVECTION, RADIATION_DIFFUSION, RADIATION_COUPLING, HYDRO_MMS, PAN_HYDROSTATIC, PAN_PERTURBED);

COMMAND_LINE_ENUM(eos_type, IDEAL, WD, IPR);
namespace hydro_scheme {
	COMMAND_LINE_ENUM(reconstruction, legacy, ppm4, ppm4_ssprk104, pan_dg);
}

enum class gravity_solver : unsigned char { fmm, multigrid, hanawa_mullen };

class options {
public:
	bool inflow_bc;
	bool reflect_bc;
	int experiment;
	bool cdisc_detect;
	bool unigrid;
	bool disable_diagnostics;
	bool bench;
	bool disable_output;
	bool disable_analytic;
	bool core_refine;
	bool gravity = true;
	gravity_solver gravity_backend = gravity_solver::fmm;
	bool multigrid_gravity_only = false;
	int boundary_multipole_degree = octotiger::multigrid::default_boundary_multipole_degree;
	int multigrid_order = 2;
	bool multigrid_cuda = false;
	bool pan_equilibrium_initial = false;
	bool pan_dual_energy = true;
	bool pan_oe = true;
    octotiger::pan_dg::time_integrator pan_time_integrator = octotiger::pan_dg::time_integrator::ssprk3;
    octotiger::pan_dg::modal_limiter pan_limiter = octotiger::pan_dg::modal_limiter::oe;
    octotiger::pan_dg::node_rule pan_nodes = octotiger::pan_dg::node_rule::legendre;
    octotiger::pan_dg::fv_fallback pan_fallback = octotiger::pan_dg::fv_fallback::off;
	bool hydro;
	hydro_scheme::reconstruction hydro_reconstruction = hydro_scheme::legacy;
	bool use_ppm4() const {
		return hydro_reconstruction == hydro_scheme::ppm4 || hydro_reconstruction == hydro_scheme::ppm4_ssprk104;
	}
	bool use_pan_dg() const { return hydro_reconstruction == hydro_scheme::pan_dg; }
    bool use_pan_dual_energy() const {
        return use_pan_dg() && pan_dual_energy && !pan_equilibrium_initial &&
            problem != PAN_HYDROSTATIC && problem != PAN_PERTURBED;
    }
	int hydro_rk_stages() const {
		return hydro_reconstruction == hydro_scheme::ppm4_ssprk104 ? hydro_scheme::ssprk104::stages :
			use_ppm4() ? 4 : use_pan_dg() ? 3 : NRK;
	}
	real hydro_cfl() const {
		return hydro_reconstruction == hydro_scheme::ppm4_ssprk104 ?
			hydro_scheme::ssprk104::ssp_coefficient * cfl : cfl;
	}
	bool radiation;
	real grad_rho_refine;
	real clight_retard;
	bool v1309;
	bool rad_implicit;
	bool rewrite_silo;
	bool silo_ghost_zones;
	bool correct_am_grav;
	// Retained for legacy configuration and serialized-option compatibility.
	bool rotating_star_amr;
	bool idle_rates;
	bool ipr_test;
  bool detected_intel_compiler;
  bool print_times_per_timestep;

	integer scf_output_frequency;
	integer silo_num_groups;
	integer amrbnd_order;
	integer extra_regrid;
	integer accretor_refine;
	integer donor_refine;
	integer min_level;
	integer max_level;
	integer ngrids;
	integer stop_step;
	integer silo_offset_x;
	integer silo_offset_y;
	integer silo_offset_z;
	integer future_wait_time;
	integer ipr_nr_maxiter;

	real dt_max;
	real eblast0;
	real rotating_star_x;
	real dual_energy_sw2;
	real dual_energy_sw1;
	real hard_dt;
	real driving_rate;
	real driving_time;
	real entropy_driving_rate;
	real entropy_driving_time;
	real omega;
	real output_dt;
	real refinement_floor;
	real stop_time;
	real theta;
	real xscale;
	real code_to_g;
	real code_to_s;
	real code_to_cm;
	real cfl;
	real rho_floor;
	real tau_floor;
	real scf_rho_floor;
	real ipr_eint_floor;
	real ipr_nr_tol;

	real sod_rhol;
	real sod_rhor;
	real sod_pl;
	real sod_pr;
	real sod_theta;
	real sod_phi;
	real sod_gamma;

	real solid_sphere_xcenter;
	real solid_sphere_ycenter;
	real solid_sphere_zcenter;
	real solid_sphere_radius;
	real solid_sphere_mass;
	real solid_sphere_rho_min;

	bool star_cell_average;
	bool star_fixed_refinement;
	real star_xcenter;
	real star_ycenter;
	real star_zcenter;
	real star_rmax;
	real star_alpha;
	real star_rho_out;
	real star_egas_out;
	real star_dr;
	real star_n;
	real star_rho_center;

	real moving_star_xvelocity;
        real moving_star_yvelocity;
        real moving_star_zvelocity;

	size_t number_gpus;
	size_t executors_per_gpu;
	size_t max_gpu_executor_queue_length;
	size_t max_kernels_fused;
  
	bool root_node_on_device;
	bool optimize_local_communication;
  int polling_threads;

	std::string input_file;
	std::string config_file;
	std::string data_dir;
	std::string output_filename;
	std::string restart_filename;
	integer n_species;
	integer n_fields;

	eos_type eos;

	problem_type problem;

	amr_boundary_type amr_boundary_kernel_type;
	interaction_host_kernel_type multipole_host_kernel_type;
	interaction_device_kernel_type multipole_device_kernel_type;
	interaction_host_kernel_type monopole_host_kernel_type;
	interaction_device_kernel_type monopole_device_kernel_type;
	interaction_host_kernel_type hydro_host_kernel_type;
	interaction_device_kernel_type hydro_device_kernel_type;

	std::vector<real> atomic_mass;
	std::vector<real> atomic_number;
	std::vector<real> X;
	std::vector<real> Z;

	template<class Arc>
	void serialize(Arc &arc, unsigned) {
		arc & eblast0;
		arc & rho_floor;
		arc & tau_floor;
		arc & scf_rho_floor;
		arc & ipr_eint_floor;
		arc & ipr_nr_tol;
		arc & ipr_test;
		arc & ipr_nr_maxiter;
		arc & sod_rhol;
		arc & sod_rhor;
		arc & sod_pl;
		arc & sod_pr;
		arc & sod_theta;
		arc & sod_phi;
		arc & sod_gamma;
		arc & solid_sphere_xcenter;
		arc & solid_sphere_ycenter;
		arc & solid_sphere_zcenter;
		arc & solid_sphere_radius;
		arc & solid_sphere_mass;
		arc & solid_sphere_rho_min;
		arc & star_cell_average;
		arc & star_fixed_refinement;
		arc & star_xcenter;
		arc & star_ycenter;
		arc & star_zcenter;
		arc & star_rmax;
		arc & star_alpha;
		arc & star_dr;
		arc & star_n;
		arc & star_rho_center;
		arc & star_rho_out;
		arc & star_egas_out;
		arc & moving_star_xvelocity;
		arc & moving_star_yvelocity;
		arc & moving_star_zvelocity;
		arc & inflow_bc;
		arc & reflect_bc;
		arc & cdisc_detect;
		arc & experiment;
		arc & unigrid;
		arc & rotating_star_amr;
		arc & rotating_star_x;
		arc & future_wait_time;
		arc & silo_offset_x;
		arc & silo_offset_y;
		arc & silo_offset_z;
		arc & scf_output_frequency;
		arc & silo_num_groups;
		arc & amrbnd_order;
		arc & dual_energy_sw1;
		arc & dual_energy_sw2;
		arc & hard_dt;
		arc & correct_am_grav;
		arc & rewrite_silo;
		arc & rad_implicit;
		arc & n_fields;
		arc & n_species;
		arc & input_file;
		arc & config_file;
		arc & hydro;
		arc & hydro_reconstruction;
		arc & pan_equilibrium_initial;
		arc & pan_dual_energy;
		arc & pan_oe;
        arc & pan_time_integrator;
        arc & pan_limiter;
        arc & pan_nodes;
        arc & pan_fallback;
		arc & gravity;
		arc & gravity_backend;
		arc & multigrid_gravity_only;
		arc & boundary_multipole_degree;
		arc & multigrid_order;
		arc & multigrid_cuda;
		arc & bench;
		arc & radiation;
		arc & multipole_host_kernel_type;
		arc & multipole_device_kernel_type;
		arc & monopole_host_kernel_type;
		arc & monopole_device_kernel_type;
		arc & hydro_host_kernel_type;
		arc & hydro_device_kernel_type;
		arc & entropy_driving_rate;
		arc & entropy_driving_time;
		arc & driving_rate;
		arc & driving_time;
		arc & refinement_floor;
		arc & ngrids;
		arc & v1309;
		arc & clight_retard;
		arc & stop_time;
		arc & min_level;
		arc & max_level;
		arc & xscale;
		arc & dt_max;
		arc & cfl;
		arc & omega;
		arc & restart_filename;
		arc & output_filename;
		arc & output_dt;
		arc & stop_step;
		arc & disable_diagnostics;
		arc & disable_output;
	  arc & disable_analytic;
		arc & theta;
		arc & core_refine;
		arc & donor_refine;
		arc & extra_regrid;
		arc & accretor_refine;
		arc & idle_rates;
		int tmp = problem;
		arc & tmp;
		problem = static_cast<problem_type>(tmp);
		tmp = eos;
		arc & tmp;
		eos = static_cast<eos_type>(tmp);
		arc & data_dir;
		arc & number_gpus;
		arc & executors_per_gpu;
		arc & max_gpu_executor_queue_length;
		arc & max_kernels_fused;
	  arc & root_node_on_device;
	  arc & optimize_local_communication;
    arc & polling_threads;
    arc & detected_intel_compiler;
    arc & print_times_per_timestep;
		arc & atomic_mass;
		arc & atomic_number;
		arc & X;
		arc & Z;
		arc & grad_rho_refine;
		arc & code_to_g;
		arc & code_to_s;
		arc & code_to_cm;
		arc & silo_ghost_zones;
	}

	bool use_multigrid_gravity() const {
		return gravity && gravity_backend != gravity_solver::fmm && !multigrid_gravity_only;
	}
	bool use_hanawa_mullen_gravity() const {
		return gravity && gravity_backend == gravity_solver::hanawa_mullen && !multigrid_gravity_only;
	}

	bool use_fmm_gravity() const {
		return gravity && gravity_backend == gravity_solver::fmm && !multigrid_gravity_only;
	}

	OCTOTIGER_EXPORT bool process_options(int argc, char *argv[]);

	static OCTOTIGER_EXPORT std::vector<hpx::id_type> all_localities;
};

OCTOTIGER_EXPORT options& opts();

template<class T = real>
struct hydro_state_t: public std::vector<T> {
	hydro_state_t() :
			std::vector<T>(opts().n_fields) {
	}
};

#endif /* OPTIONS_HPP_ */

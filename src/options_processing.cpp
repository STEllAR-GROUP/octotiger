//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "octotiger/common_kernel/interaction_constants.hpp"
#include "octotiger/defs.hpp"
#include "octotiger/grid.hpp"
#include "octotiger/options.hpp"
#include "octotiger/physcon.hpp"

#include <boost/program_options.hpp>
#if HPX_VERSION_FULL > 0x010600
// Can't find hpx::find_all_localities() in newer HPX versions without this header
#include <hpx/modules/runtime_distributed.hpp>
#endif

#include <cmath>
#include <iosfwd>
#include <sstream>
#include <string>
#include <vector>

#include <fstream>

#define IN_OPTIONS_CPP

constexpr double mass_solar = 1.2969;
constexpr double number_solar = 1.0994;
constexpr double X_solar = 0.7068;
constexpr double Z_solar = 0.0181;

inline std::string to_string(const std::string &str) {
	return str;
}

inline std::string to_string(const double &num) {
	std::ostringstream strm;
	strm << std::scientific << num;
	return strm.str();
}

inline std::string to_string(const int &num) {
	return std::to_string(num);
}

inline std::string to_string(const size_t &num) {
	return std::to_string(num);
}

inline std::string to_string(const bool &b) {
	return b ? "T" : "F";
}

bool options::process_options(int argc, char *argv[]) {
	namespace po = boost::program_options;
	code_to_s = code_to_g = code_to_cm = 1.0;

	po::options_description command_opts("options");
	// clang-format off
	command_opts.add_options()																							  //
		("help", "produce help message")("xscale", po::value<double>(&(opts().xscale))->default_value(1.0), "grid scale") //
		("dt_max", po::value<double>(&(opts().dt_max))->default_value(0.333333), "max allowed pct change for positive fields in a timestep")															   //
		("cfl", po::value<double>(&(opts().cfl))->default_value(0.4), "cfl factor")												   //
		("omega", po::value<double>(&(opts().omega))->default_value(0.0), "(initial) angular frequency")						   //
		("v1309", po::value<bool>(&(opts().v1309))->default_value(false), "V1309 subproblem of DWD")							   //
		("idle_rates", po::value<bool>(&(opts().idle_rates))->default_value(false), "show idle rates and locality info in SILO")   //
		("eblast0", po::value<double>(&(opts().eblast0))->default_value(1.0), "energy for blast wave")							   //
		("rho_floor", po::value<double>(&(opts().rho_floor))->default_value(0.0), "density floor")								   //
		("tau_floor", po::value<double>(&(opts().tau_floor))->default_value(0.0), "entropy tracer floor")						   //
		("sod_rhol", po::value<double>(&(opts().sod_rhol))->default_value(1.0), "density in the left part of the grid")			   //
		("sod_rhor", po::value<double>(&(opts().sod_rhor))->default_value(0.125), "density in the right part of the grid")		   //
		("sod_pl", po::value<double>(&(opts().sod_pl))->default_value(1.0), "pressure in the left part of the grid")			   //
		("sod_pr", po::value<double>(&(opts().sod_pr))->default_value(0.1), "pressure in the right part of the grid")			   //
		("sod_theta", po::value<double>(&(opts().sod_theta))->default_value(0.0), "angle made by diaphragm normal w/x-axis (deg)") //
		("sod_phi", po::value<double>(&(opts().sod_phi))->default_value(90.0), "angle made by diaphragm normal w/z-axis (deg)")	   //
		("gas_gamma", po::value<double>(&(opts().gas_gamma))->default_value(5.0/3.0), "ratio of specific heats for gas")			   //
		("solid_sphere_xcenter", po::value<double>(&(opts().solid_sphere_xcenter))->default_value(0.25), "x-position of the sphere center") //
		("solid_sphere_ycenter", po::value<double>(&(opts().solid_sphere_ycenter))->default_value(0.0), "y-position of the sphere center") //
		("solid_sphere_zcenter", po::value<double>(&(opts().solid_sphere_zcenter))->default_value(0.0), "z-position of the sphere center")																							//
		("solid_sphere_radius", po::value<double>(&(opts().solid_sphere_radius))->default_value(1.0 / 3.0), "radius of the sphere") //
		("solid_sphere_mass", po::value<double>(&(opts().solid_sphere_mass))->default_value(1.0), "total mass enclosed inside the sphere") //
		("solid_sphere_rho_min", po::value<double>(&(opts().solid_sphere_rho_min))->default_value(1.0e-12), "minimal density outside (and within) the sphere")																 //
		("star_xcenter", po::value<double>(&(opts().star_xcenter))->default_value(0.0), "x-position of the star center") //
		("star_ycenter", po::value<double>(&(opts().star_ycenter))->default_value(0.0), "y-position of the star center") //
		("star_zcenter", po::value<double>(&(opts().star_zcenter))->default_value(0.0), "z-position of the star center") //
		("star_n", po::value<double>(&(opts().star_n))->default_value(1.5), "polytropic index of the star")				 //
		("star_rmax", po::value<double>(&(opts().star_rmax))->default_value(1.0 / 3.0), "maximal star radius")			 //
		("star_dr", po::value<double>(&(opts().star_dr))->default_value(1.0 / (3.0 * 128.0)), "differential radius for solving the Lane-Emden equation") //
		("star_alpha", po::value<double>(&(opts().star_alpha))->default_value(1.0 / (3.0 * 3.65375)), "scaling factor for the Lane-Emden equation") // for default n=3/2, ksi_1=3.65375 and alpha=rmax/ksi_1
		("star_rho_center", po::value<double>(&(opts().star_rho_center))->default_value(1.0), "density at the center of the star") //
		("star_rho_out", po::value<double>(&(opts().star_rho_out))->default_value(1.0e-10), "density outside the star")			   //
		("star_egas_out", po::value<double>(&(opts().star_egas_out))->default_value(1.0e-10), "gas energy outside the star")	   //
		("moving_star_xvelocity", po::value<double>(&(opts().moving_star_xvelocity))->default_value(1.0), "velocity of the star in the x-direction") //
		("moving_star_yvelocity", po::value<double>(&(opts().moving_star_yvelocity))->default_value(1.0), "velocity of the star in the y-direction") //
		("moving_star_zvelocity", po::value<double>(&(opts().moving_star_zvelocity))->default_value(1.0), "velocity of the star in the z-direction")																					 //
		("clight_retard", po::value<double>(&(opts().clight_retard))->default_value(1.0), "retardation factor for speed of light")	 //
		("driving_rate", po::value<double>(&(opts().driving_rate))->default_value(0.0), "angular momentum loss driving rate")		 //
		("driving_time", po::value<double>(&(opts().driving_time))->default_value(0.0), "A.M. driving rate time")					 //
		("entropy_driving_time", po::value<double>(&(opts().entropy_driving_time))->default_value(0.0), "entropy driving rate time") //
		("entropy_driving_rate", po::value<double>(&(opts().entropy_driving_rate))->default_value(0.0), "entropy loss driving rate") //
		("future_wait_time", po::value<int>(&(opts().future_wait_time))->default_value(-1), "")										 //
		("silo_offset_x", po::value<int>(&(opts().silo_offset_x))->default_value(0), "")											 //
		("silo_offset_y", po::value<int>(&(opts().silo_offset_y))->default_value(0), "")											 //
		("silo_offset_z", po::value<int>(&(opts().silo_offset_z))->default_value(0), "")											 //
		("amrbnd_order", po::value<int>(&(opts().amrbnd_order))->default_value(1), "amr boundary interpolation order")				 //
		("scf_output_frequency", po::value<int>(&(opts().scf_output_frequency))->default_value(25), "Frequency of SCF output")		 //
		("scf_rho_floor", po::value<double>(&(opts().scf_rho_floor))->default_value(1.0e-12), "scf density floor")					 //
		("silo_num_groups", po::value<int>(&(opts().silo_num_groups))->default_value(-1), "Number of SILO I/O groups")				 //
		("core_refine", po::value<bool>(&(opts().core_refine))->default_value(false), "refine cores by one more level")				 //
		("grad_rho_refine", po::value<double>(&(opts().grad_rho_refine))->default_value(-1.0), "density gradient refinement criteria (-1=off)")																		//
		("accretor_refine", po::value<int>(&(opts().accretor_refine))->default_value(0), "number of extra levels for accretor") //
		("extra_regrid", po::value<int>(&(opts().extra_regrid))->default_value(0), "number of extra regrids on startup")		//
		("donor_refine", po::value<int>(&(opts().donor_refine))->default_value(0), "number of extra levels for donor")			//
		("ngrids", po::value<int>(&(opts().ngrids))->default_value(-1), "fix numbger of grids")									//
		("refinement_floor", po::value<double>(&(opts().refinement_floor))->default_value(1.0e-3), "density refinement floor")	//
		("theta", po::value<double>(&(opts().theta))->default_value(0.5), "controls nearness determination for FMM, must be between 1/3 and 1/2")				   //
		("eos", po::value<eos_type>(&(opts().eos))->default_value(IDEAL), "gas equation of state") //
		("ipr_nr_tol", po::value<double>(&(opts().ipr_nr_tol))->default_value(1.48e-08), "Newton-Raphson tolerance for solving ideal gas plus radiation eos") //
		("ipr_nr_maxiter", po::value<int>(&(opts().ipr_nr_maxiter))->default_value(50), "Newton-Raphson max iterations for solving ideal gas plus radiation eos")														//
		("ipr_test", po::value<bool>(&(opts().ipr_test))->default_value(false), "test consistency of the ideal gas plus radiation eos") //
		("ipr_eint_floor", po::value<double>(&(opts().ipr_eint_floor))->default_value(0.0), "floor thermal energy for ideal gas plus radiation eos")													  //
		("hydro", po::value<bool>(&(opts().hydro))->default_value(true), "hydro on/off")							  //
		("periodic", po::value<bool>(&(opts().periodic))->default_value(false), "periodic hydro boundary conditions") //
		("radiation", po::value<bool>(&(opts().radiation))->default_value(false), "radiation on/off")				  //
		("correct_am_hydro", po::value<bool>(&(opts().correct_am_hydro))->default_value(false), "Angular momentum correction switch for hydro") //
		("fmm_expansion_degree", po::value<int>(&opts().fmm_expansion_degree)->default_value(3), "Maximum total degree of the FMM expansion (3, 4 or 5)")
		("gravity_stf", po::value<bool>(&(opts().gravity_stf))->default_value(false), "Store five quadrupole and seven octupole components in symmetric trace-free form")
		("correct_am_grav", po::value<bool>(&(opts().correct_am_grav))->default_value(true), "Angular momentum correction switch for gravity")																	  //
		("rewrite_silo", po::value<bool>(&(opts().rewrite_silo))->default_value(false), "rewrite silo and exit")			  //
		("rad_implicit", po::value<bool>(&(opts().rad_implicit))->default_value(true), "implicit radiation on/off")			  //
		("gravity", po::value<bool>(&(opts().gravity))->default_value(true), "gravity on/off")								  //
		("bench", po::value<bool>(&(opts().bench))->default_value(false), "run benchmark")									  //
		("datadir", po::value<std::string>(&(opts().data_dir))->default_value("./"), "directory for output")				  //
		("output", po::value<std::string>(&(opts().output_filename))->default_value(""), "filename for output")				  //
		("odt", po::value<double>(&(opts().output_dt))->default_value(1.0 / 100.0), "output frequency")						  //
		("dual_energy_sw1", po::value<double>(&(opts().dual_energy_sw1))->default_value(0.001), "dual energy switch 1")		  //
		("dual_energy_sw2", po::value<double>(&(opts().dual_energy_sw2))->default_value(0.1), "dual energy switch 2")		  //
		("hard_dt", po::value<double>(&(opts().hard_dt))->default_value(-1), "timestep size")								  //
		("experiment", po::value<int>(&(opts().experiment))->default_value(0), "experiment")								  //
		("unigrid", po::value<bool>(&(opts().unigrid))->default_value(false), "unigrid")									  //
		("inflow_bc", po::value<bool>(&(opts().inflow_bc))->default_value(false), "Inflow Boundary Conditions")				  //
		("reflect_bc", po::value<bool>(&(opts().reflect_bc))->default_value(false), "Reflecting Boundary Conditions")		  //
		("cdisc_detect", po::value<bool>(&(opts().cdisc_detect))->default_value(true), "PPM contact discontinuity detection") //
		("disable_output", po::value<bool>(&(opts().disable_output))->default_value(false), "disable silo output")			  //
		("disable_analytic", po::value<bool>(&(opts().disable_analytic))->default_value(false), "disable analytic step")	  //
		("disable_diagnostics", po::value<bool>(&(opts().disable_diagnostics))->default_value(false), "disable diagnostics")  //
		("problem", po::value<problem_type>(&(opts().problem))->default_value(NONE), "problem type")						  //
		("restart_filename", po::value<std::string>(&(opts().restart_filename))->default_value(""), "restart filename")		  //
		("stop_time", po::value<double>(&(opts().stop_time))->default_value(std::numeric_limits<double>::max()), "time to end simulation") //
		("stop_step", po::value<int>(&(opts().stop_step))->default_value(std::numeric_limits<int>::max() - 1), "number of timesteps to run")																				//
		("min_level", po::value<int>(&(opts().min_level))->default_value(1), "minimum number of refinement levels") //
		("max_level", po::value<int>(&(opts().max_level))->default_value(1), "maximum number of refinement levels") //
		("amr_boundary_kernel_type", po::value<amr_boundary_type>(&(opts().amr_boundary_kernel_type))->default_value(AMR_OPTIMIZED), "amr completion kernel type") //
#ifdef OCTOTIGER_HAVE_KOKKOS		   // Changing default kernel to kokkos
		("multipole_host_kernel_type", po::value<interaction_host_kernel_type>(&(opts().multipole_host_kernel_type))->default_value(KOKKOS), "Host kernel type for multipole interactions ") //
		("multipole_device_kernel_type", po::value<interaction_device_kernel_type>(&(opts().multipole_device_kernel_type))->default_value(OFF), "Device kernel type for multipole interactions ") //
		("monopole_host_kernel_type", po::value<interaction_host_kernel_type>(&(opts().monopole_host_kernel_type))->default_value(KOKKOS), "Host kernel type for monopole interactions ") //
		("monopole_device_kernel_type", po::value<interaction_device_kernel_type>(&(opts().monopole_device_kernel_type))->default_value(OFF), "Device kernel type for monopole interactions ") //
		("hydro_host_kernel_type", po::value<interaction_host_kernel_type>(&(opts().hydro_host_kernel_type))->default_value(KOKKOS), "Host kernel type for the hydro solver ") //
		("hydro_device_kernel_type", po::value<interaction_device_kernel_type>(&(opts().hydro_device_kernel_type))->default_value(OFF), "Device kernel type for the hydro solver ") //
#else
		("multipole_host_kernel_type", po::value<interaction_host_kernel_type>(&(opts().multipole_host_kernel_type))->default_value(VC), "Host kernel type for multipole interactions ") //
		("multipole_device_kernel_type", po::value<interaction_device_kernel_type>(&(opts().multipole_device_kernel_type))->default_value(OFF), "Device kernel type for multipole interactions ") //
		("monopole_host_kernel_type", po::value<interaction_host_kernel_type>(&(opts().monopole_host_kernel_type))->default_value(VC), "Host kernel type for monopole interactions ") //
		("monopole_device_kernel_type", po::value<interaction_device_kernel_type>(&(opts().monopole_device_kernel_type))->default_value(OFF), "Device kernel type for monopole interactions ") //
		("hydro_host_kernel_type", po::value<interaction_host_kernel_type>(&(opts().hydro_host_kernel_type))->default_value(LEGACY), "Host kernel type for the hydro solver ") //
		("hydro_device_kernel_type", po::value<interaction_device_kernel_type>(&(opts().hydro_device_kernel_type))->default_value(OFF), "Device kernel type for the hydro solver ") //
#endif
		("number_gpus", po::value<size_t>(&(opts().number_gpus))->default_value(size_t(0)), "cuda streams per HPX locality") //
		("executors_per_gpu", po::value<size_t>(&(opts().executors_per_gpu))->default_value(size_t(0)), "cuda streams per GPU (per locality)") //
		("max_gpu_executor_queue_length", po::value<size_t>(&(opts().max_gpu_executor_queue_length))->default_value(size_t(5)), "How many launches should be buffered before using the CPU") //
		("polling-threads", po::value<int>(&(opts().polling_threads))->default_value(0), "Enable dedicated HPX thread pool for cuda/network polling using N threads!") //
		("max_kernels_fused", po::value<size_t>(&(opts().max_kernels_fused))->default_value(size_t(1)), "Maximum numbers of kernels combined into one by the dynamic work aggegation") //
		("root_node_on_device", po::value<bool>(&(opts().root_node_on_device))->default_value(true), "Offload root node gravity kernels to the GPU? May degrade performance given weak GPUs") //
		("optimize_local_communication", po::value<bool>(&(opts().optimize_local_communication))->default_value(true), "Use pointers of neighbors in local subgrids directly") //
		("print_times_per_timestep", po::value<bool>(&(opts().print_times_per_timestep))->default_value(false), "Print times per timestep during cleanup")																		//
		("input_file", po::value<std::string>(&(opts().input_file))->default_value(""), "input file for test problems") //
		("config_file", po::value<std::string>(&(opts().config_file))->default_value(""), "configuration file")			//
		("n_species", po::value<int>(&(opts().n_species))->default_value(5), "number of mass species")					//
		("atomic_mass", po::value<std::vector<double>>(&(opts().atomic_mass))->multitoken(), "atomic masses")			//
		("atomic_number", po::value<std::vector<double>>(&(opts().atomic_number))->multitoken(), "atomic numbers")		//
		("code_to_g", po::value<double>(&(opts().code_to_g))->default_value(1), "code units to grams")					//
		("code_to_cm", po::value<double>(&(opts().code_to_cm))->default_value(1), "code units to centimeters")			//
		("code_to_s", po::value<double>(&(opts().code_to_s))->default_value(1), "code units to seconds")				//
		("rotating_star_amr", po::value<bool>(&(opts().rotating_star_amr))->default_value(false), "rotating star with AMR boundary in star")																		   //
		("rotating_star_x", po::value<double>(&(opts().rotating_star_x))->default_value(0.0), "x center of rotating_star") //
		("rad_diff_Er0", po::value<double>(&(opts().rad_diff_Er0))->default_value(1.0), "radiation diffusion test - maximum radiation energy density (cgs)") //
		("rad_diff_rho0", po::value<double>(&(opts().rad_diff_rho0))->default_value(1.0), "radiation diffusion test - background mass density (cgs)") //
		("rad_diff_t0", po::value<double>(&(opts().rad_diff_t0))->default_value(1.0), "radiation diffusion test - initial time (must be > 0)  (cgs)") //
		("kappa0", po::value<double>(&(opts().kappa0))->default_value(0.0), "constant of proportionality for absorption coefficient power law (cgs)") //
		("kappa_rho_exp", po::value<double>(&(opts().kappa_rho_exp))->default_value(0.0), "density exponent for absorption coefficient power law") //
		("kappa_T_exp", po::value<double>(&(opts().kappa_T_exp))->default_value(0.0), "temperature exponent for absorption coefficient power law") //
		("sigma0", po::value<double>(&(opts().sigma0))->default_value(0.2), " for scattering coefficient power law") //
		("sigma_rho_exp", po::value<double>(&(opts().sigma_rho_exp))->default_value(0.0), "density exponent for scattering coefficient power law") //
		("sigma_T_exp", po::value<double>(&(opts().sigma_T_exp))->default_value(0.0), "temperature exponent for scattering coefficient power law") //
		;
	// clang-format on
	boost::program_options::variables_map vm;
	// po::store(po::parse_command_line(argc, argv, command_opts), vm);
	po::store(po::command_line_parser(argc, argv).options(command_opts).allow_unregistered().run(), vm);
	po::notify(vm);
	if (vm.count("help")) {
		std::cout << command_opts << "\n";
		return false;
	}
	if (!config_file.empty()) {
		std::ifstream cfg_fs{vm["config_file"].as<std::string>()};
		if (cfg_fs) {
			po::store(po::parse_config_file(cfg_fs, command_opts), vm);
		} else {
			printf("Configuration file %s not found!\n", config_file.c_str());
			return false;
		}
	}
	po::notify(vm);
	if (opts().silo_num_groups == -1) {
		opts().silo_num_groups = hpx::find_all_localities().size();
	}
	if (opts().problem == DWD) {
		opts().n_species = std::max(int(5), int(opts().n_species));
	}
	if (opts().problem == MOVING_STAR || opts().problem == ROTATING_STAR) {
		opts().n_species = std::max(int(2), int(opts().n_species));
	}
	n_fields = n_species + 10;
	if (!opts().restart_filename.empty()) {
		FILE *fp = fopen(opts().restart_filename.c_str(), "rb");
		if (fp == NULL) {
			printf("restart.silo does not exist or invalid permissions\n");
			sleep(10);
			abort();
		} else {
			fclose(fp);
		}
		load_options_from_silo(opts().restart_filename);
	}
	if (opts().executors_per_gpu > 0 && opts().number_gpus == 0) {
		opts().number_gpus = 1;
	}
	if (opts().fmm_expansion_degree < 3 || opts().fmm_expansion_degree > 5) {
		std::cerr << "fmm_expansion_degree must be 3, 4 or 5\n";
		return false;
	}
	if (opts().theta < octotiger::fmm::THETA_FLOOR) {
		std::cerr << "theta " << theta << " is too small since Octo-Tiger was compiled for a minimum of " << octotiger::fmm::THETA_FLOOR
				  << std::endl;
		std::cerr << "Either increase theta or recompile with a new theta minimum using the cmake parameter OCTOTIGER_THETA_MINIMUM";
		abort();
	}
	if (opts().correct_am_hydro) {
		std::cerr << std::endl;
		std::cerr << "WARNING: correct_am_hydro=1 is obsolete, setting to 0" << std::endl;
		std::cerr << "(pausing for 10 seconds)" << std::endl;
		opts().correct_am_hydro = 0;
		hpx::this_thread::sleep_for(std::chrono::seconds(10));
	}
	opts().detected_intel_compiler = false;

#ifdef __VERSION__
	std::string compiler_version = std::string(__VERSION__);
	std::cout << "Using compiler " << compiler_version << std::endl;
	if (compiler_version.find("intel") != std::string::npos) {
		std::cout << "Detected Intel compiler..." << '\n';
		opts().detected_intel_compiler = true;
	}
#endif
	while (atomic_number.size() < opts().n_species) {
		atomic_number.push_back(number_solar);
	}
	while (atomic_mass.size() < opts().n_species) {
		atomic_mass.push_back(mass_solar);
	}
	{
#define SHOW(opt) std::cout << std::string(#opt) << " = " << to_string(opt) << '\n';
		std::cout << "atomic_number=";
		for (auto r : atomic_number) {
			std::cout << std::to_string(r) << ',';
		}
		std::cout << '\n';
		std::cout << "atomic_mass=";
		for (auto r : atomic_mass) {
			std::cout << std::to_string(r) << ',';
		}
		std::cout << '\n';
		const auto num_loc = hpx::find_all_localities().size();
		if (silo_num_groups > num_loc) {
			printf("Number of SILO file groups cannot be greater than number of localities. Setting silo_num_groupds to %li\n", num_loc);
			silo_num_groups = num_loc;
		}
		SHOW(accretor_refine);
		SHOW(amr_boundary_kernel_type);
		SHOW(amrbnd_order);
		SHOW(bench);
		SHOW(cdisc_detect);
		SHOW(cfl);
		SHOW(clight_retard);
		SHOW(code_to_cm);
		SHOW(code_to_g);
		SHOW(code_to_s);
		SHOW(config_file);
		SHOW(core_refine);
		SHOW(correct_am_grav);
		SHOW(gravity_stf);
		SHOW(fmm_expansion_degree);
		SHOW(correct_am_hydro);
		SHOW(data_dir);
		SHOW(disable_analytic);
		SHOW(disable_diagnostics);
		SHOW(disable_output);
		SHOW(donor_refine);
		SHOW(driving_rate);
		SHOW(driving_time);
		SHOW(dt_max);
		SHOW(dual_energy_sw1);
		SHOW(dual_energy_sw2);
		SHOW(eblast0);
		SHOW(entropy_driving_rate);
		SHOW(entropy_driving_time);
		SHOW(eos);
		SHOW(executors_per_gpu);
		SHOW(experiment);
		SHOW(extra_regrid);
		SHOW(future_wait_time);
		SHOW(grad_rho_refine);
		SHOW(gravity);
		SHOW(hard_dt);
		SHOW(hydro);
		SHOW(hydro_device_kernel_type);
		SHOW(hydro_host_kernel_type);
		SHOW(idle_rates);
		SHOW(inflow_bc);
		SHOW(input_file);
		SHOW(ipr_eint_floor);
		SHOW(ipr_nr_maxiter);
		SHOW(ipr_nr_tol);
		SHOW(ipr_test);
		SHOW(kappa0);
		SHOW(kappa_rho_exp);
		SHOW(kappa_T_exp);
		SHOW(max_gpu_executor_queue_length);
		SHOW(max_kernels_fused);
		SHOW(max_level);
		SHOW(min_level);
		SHOW(monopole_device_kernel_type);
		SHOW(monopole_host_kernel_type);
		SHOW(moving_star_xvelocity);
		SHOW(moving_star_yvelocity);
		SHOW(moving_star_zvelocity);
		SHOW(multipole_device_kernel_type);
		SHOW(multipole_host_kernel_type);
		SHOW(n_species);
		SHOW(ngrids);
		SHOW(number_gpus);
		SHOW(omega);
		SHOW(optimize_local_communication);
		SHOW(output_dt);
		SHOW(output_filename);
		SHOW(periodic);
		SHOW(polling_threads);
		SHOW(print_times_per_timestep);
		SHOW(problem);
		SHOW(rad_diff_Er0);
		SHOW(rad_diff_rho0);
		SHOW(rad_diff_t0);
		SHOW(rad_implicit);
		SHOW(radiation);
		SHOW(refinement_floor);
		SHOW(reflect_bc);
		SHOW(restart_filename);
		SHOW(rewrite_silo);
		SHOW(rho_floor);
		SHOW(root_node_on_device);
		SHOW(rotating_star_amr);
		SHOW(rotating_star_x);
		SHOW(scf_output_frequency);
		SHOW(scf_rho_floor);
		SHOW(sigma0);
		SHOW(sigma_rho_exp);
		SHOW(sigma_T_exp);
		SHOW(silo_num_groups);
		SHOW(silo_offset_x);
		SHOW(silo_offset_y);
		SHOW(silo_offset_z);
		SHOW(gas_gamma);
		SHOW(sod_phi);
		SHOW(sod_pl);
		SHOW(sod_pr);
		SHOW(sod_rhol);
		SHOW(sod_rhor);
		SHOW(sod_theta);
		SHOW(solid_sphere_mass);
		SHOW(solid_sphere_radius);
		SHOW(solid_sphere_rho_min);
		SHOW(solid_sphere_xcenter);
		SHOW(solid_sphere_ycenter);
		SHOW(solid_sphere_zcenter);
		SHOW(star_alpha);
		SHOW(star_dr);
		SHOW(star_egas_out);
		SHOW(star_n);
		SHOW(star_rho_center);
		SHOW(star_rho_out);
		SHOW(star_rmax);
		SHOW(star_xcenter);
		SHOW(star_ycenter);
		SHOW(star_zcenter);
		SHOW(stop_step);
		SHOW(stop_time);
		SHOW(tau_floor);
		SHOW(theta);
		SHOW(unigrid);
		SHOW(v1309);
		SHOW(xscale);
	}
	normalize_constants();
	if (opts().problem == DWD) {
		if (opts().restart_filename == "" && opts().disable_diagnostics) {
			printf("Diagnostics must be enabled for DWD\n");
			sleep(10);
			abort();
		}
	}
	// Check parameters if we hit any implementation limitation as in
	// unsupported kernel configurations
	if (opts().periodic && opts().gravity) {
		std::cerr << "ERROR! Periodic hydro boundaries require gravity to be disabled (--gravity=0)." << std::endl;
		abort();
	}
	if (opts().gravity) {
#ifdef OCTOTIGER_DISABLE_ILIST
		std::cerr << "ERROR! Gravity is turned on but Octo-Tiger was compiled without interaction list" << std::endl
				  << "Either run a scenario without gravity, or remove OCTOTIGER_DISABLE_ILIST from cmake and recompile!" << std::endl;
		abort();
#endif
		if (opts().multipole_device_kernel_type == interaction_device_kernel_type::CUDA &&
			opts().multipole_host_kernel_type == interaction_host_kernel_type::KOKKOS) {
			std::cerr << std::endl << "ERROR: ";
			std::cerr << "Due to a current implementation limitation in the load balancing, "
					  << " multipole cuda device kernels cannot be mixed with the respective kokkos host kernel!" << std::endl
					  << " Please choose a different host kernel "
					  << "(or move to kokkos device kernel with --multipole_device_kernel_type=KOKKOS_CUDA)" << std::endl;
			abort();
		}
		if (opts().monopole_device_kernel_type == interaction_device_kernel_type::CUDA &&
			opts().monopole_host_kernel_type == interaction_host_kernel_type::KOKKOS) {
			std::cerr << std::endl << "ERROR: ";
			std::cerr << "Due to a current implementation limitation in the load balancing, "
					  << " monopole cuda device kernels cannot be mixed with the respective kokkos host kernel!" << std::endl
					  << " Please choose a different host kernel "
					  << "(or move to kokkos device kernel with --monopole_device_kernel_type=KOKKOS_CUDA)" << std::endl;
			abort();
		}
		if (opts().multipole_device_kernel_type == interaction_device_kernel_type::HIP &&
			opts().multipole_host_kernel_type == interaction_host_kernel_type::KOKKOS) {
			std::cerr << std::endl << "ERROR: ";
			std::cerr << "Due to a current implementation limitation in the load balancing, "
					  << " multipole hip device kernels cannot be mixed with the respective kokkos host kernel!" << std::endl
					  << " Please choose a different host kernel "
					  << "(or move to kokkos device kernel with --multipole_device_kernel_type=KOKKOS_HIP)" << std::endl;
			abort();
		}
		if (opts().monopole_device_kernel_type == interaction_device_kernel_type::HIP &&
			opts().monopole_host_kernel_type == interaction_host_kernel_type::KOKKOS) {
			std::cerr << std::endl << "ERROR: ";
			std::cerr << "Due to a current implementation limitation in the load balancing, "
					  << " monopole hip device kernels cannot be mixed with the respective kokkos host kernel!" << std::endl
					  << " Please choose a different host kernel "
					  << "(or move to kokkos device kernel with --monopole_device_kernel_type=KOKKOS_HIP)" << std::endl;
			abort();
		}
#ifndef OCTOTIGER_HAVE_VC
		if (opts().monopole_host_kernel_type == interaction_host_kernel_type::VC) {
			std::cerr << std::endl << "ERROR: ";
			std::cerr << "Octotiger has been compiled without Vc support!" << " Choose a different --monopole_host_kernel_type!"
					  << std::endl;
			abort();
		}
		if (opts().multipole_host_kernel_type == interaction_host_kernel_type::VC) {
			std::cerr << std::endl << "ERROR: ";
			std::cerr << "Octotiger has been compiled without Vc support! " << "Choose a different --multipole_host_kernel_type!"
					  << std::endl;
			abort();
		}
#endif
#ifndef OCTOTIGER_HAVE_KOKKOS
		if (opts().monopole_host_kernel_type == interaction_host_kernel_type::KOKKOS) {
			std::cerr << std::endl << "ERROR: ";
			std::cerr << "Octotiger has been compiled without Kokkos support!" << " Choose a different --monopole_host_kernel_type!"
					  << std::endl;
			abort();
		}
		if (opts().multipole_host_kernel_type == interaction_host_kernel_type::KOKKOS) {
			std::cerr << std::endl << "ERROR: ";
			std::cerr << "Octotiger has been compiled without Kokkos support! " << " Choose a different --multipole_host_kernel_type!"
					  << std::endl;
			abort();
		}
#endif

#ifndef OCTOTIGER_HAVE_CUDA
		if (opts().monopole_device_kernel_type == interaction_device_kernel_type::CUDA) {
			std::cerr << std::endl << "ERROR: ";
			std::cerr << "Octotiger has been compiled without CUDA support!" << " Choose a different --monopole_device_kernel_type!"
					  << std::endl;
			abort();
		}
		if (opts().multipole_device_kernel_type == interaction_device_kernel_type::CUDA) {
			std::cerr << std::endl << "ERROR: ";
			std::cerr << "Octotiger has been compiled without CUDA support! " << " Choose a different --multipole_device_kernel_type!"
					  << std::endl;
			abort();
		}
#endif
	}
	if (opts().hydro_host_kernel_type == interaction_host_kernel_type::VC) {
		std::cerr << std::endl
				  << "ERROR: hydro host VC kernel is experimental - use either LEGACY or "
					 "KOKKOS (or disable this error for a dev/test build!) ";
		abort();
	}
	if (opts().eos == IPR) {
		if ((opts().hydro_host_kernel_type != interaction_host_kernel_type::VC) &&
			(opts().hydro_host_kernel_type != interaction_host_kernel_type::LEGACY)) {
			std::cerr << std::endl << "ERROR: ";
			std::cerr
				<< "The ideal gas plus radiation (ipr) eos is currently only supported with LEGACY host kernel types of the hydro solver!"
				<< std::endl
				<< " Choose either a LEGACY for hydro host kernel type or use a different eos!" << std::endl;
			abort();
		}
		if (opts().hydro_device_kernel_type != OFF) {
			std::cerr << std::endl << "ERROR: ";
			std::cerr << "The ideal gas plus radiation (ipr) eos is currently only supported on the host!" << std::endl
					  << " Choose OFF for hydro device kernel type or use a different eos!" << std::endl;
			abort();
		}
		if (opts().cdisc_detect) {
			std::cerr << std::endl << "ERROR: ";
			std::cerr << "The ideal gas plus radiation (ipr) eos is currently not supported with discontiniuty detection!" << std::endl
					  << " Either set cdisc_detect to off or use a different eos!" << std::endl;
			abort();
		}
		if (opts().radiation) {
			std::cerr << std::endl << "ERROR: ";
			std::cerr << "The ideal gas plus radiation (ipr) eos is currently not supported together with radiation field on!" << std::endl
					  << " Either set radiation to off or use a different eos!" << std::endl;
			abort();
		}
	}
	if (opts().executors_per_gpu < 1 && (opts().monopole_device_kernel_type != OFF || opts().multipole_device_kernel_type != OFF ||
										 opts().hydro_device_kernel_type != OFF)) {
		std::cerr << std::endl << "ERROR: ";
		std::cerr << "You have chosen an GPU kernel, however, you did not specify --executors_per_gpu > 0" << std::endl
				  << " Choose a different kernel or add at least one or more executors via --executors_per_gpu=X" << std::endl;
		abort();
	}
	if (opts().max_kernels_fused < 1 && (opts().monopole_device_kernel_type != OFF || opts().multipole_device_kernel_type != OFF ||
										 opts().hydro_device_kernel_type != OFF)) {
		std::cerr << std::endl << "ERROR: ";
		std::cerr << "minimum value for --max_kernels_fused is 1 when a GPU kernel is active!" << std::endl;
		abort();
	}
	if (opts().monopole_device_kernel_type == OFF && opts().monopole_host_kernel_type == DEVICE_ONLY ||
		opts().multipole_device_kernel_type == OFF && opts().multipole_host_kernel_type == DEVICE_ONLY ||
		opts().hydro_device_kernel_type == OFF && opts().hydro_host_kernel_type == DEVICE_ONLY) {
		std::cerr << std::endl << "ERROR: ";
		std::cerr << "You have disabled both host kernel- and device kernel execution!" << std::endl
				  << " Choose a different host or device kernel type!" << std::endl;
		abort();
	}
#ifdef OCTOTIGER_HAVE_FAST_FP
	if (opts().monopole_device_kernel_type != OFF && opts().monopole_host_kernel_type != DEVICE_ONLY ||
		opts().multipole_device_kernel_type != OFF && opts().multipole_host_kernel_type != DEVICE_ONLY ||
		opts().hydro_device_kernel_type != OFF && opts().hydro_host_kernel_type != DEVICE_ONLY) {
		std::cerr << std::endl << "ERROR: ";
		std::cerr << std::endl << "Octotiger has been build with OCTOTIGER_WITH_FAST_FP_CONTRACT=ON ";
		std::cerr
			<< " - This build configuration only supports either the host or the device kernel active, not both of them at the same time!"
			<< std::endl
			<< "Disable either the device kernel (OFF) or the host kernel (DEVICE_ONLY)." << std::endl;
		abort();
	}
#ifdef OCTOTIGER_HAVE_HIP
	if (opts().monopole_host_kernel_type == DEVICE_ONLY) {
		std::cerr << "\nWARNING: Monopole DEVICE_ONLY is currently not fully supported in HIP builds!!" << std::endl;
		std::cerr << "p2m kernel always executed on the cpu in this build..." << std::endl << std::endl;
		sleep(1);
	}

#endif
#endif

	return true;
}

std::vector<hpx::id_type> options::all_localities = {};

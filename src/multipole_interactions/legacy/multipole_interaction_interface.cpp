//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "octotiger/multipole_interactions/legacy/multipole_interaction_interface.hpp"
#include "octotiger/multipole_interactions/legacy/multipole_cpu_kernel.hpp"
#include "octotiger/multipole_interactions/util/calculate_stencil.hpp"

#include "octotiger/common_kernel/interactions_iterators.hpp"
#include "octotiger/common_kernel/gravity_performance_counters.hpp"

#include "octotiger/options.hpp"

#include <algorithm>
#include <array>
#include <vector>

#include <aligned_buffer_util.hpp>
#include <buffer_manager.hpp>

#ifdef HPX_HAVE_APEX
#include <apex_api.hpp>
#endif

namespace octotiger {
namespace fmm {
    namespace multipole_interactions {
        size_t& multipole_interaction_interface::cpu_launch_counter() {
            static thread_local size_t cpu_launch_counter_ = 0;
            return cpu_launch_counter_;
        }
        size_t& multipole_interaction_interface::cuda_launch_counter() {
            static thread_local size_t cuda_launch_counter_ = 0;
            return cuda_launch_counter_;
        }
        size_t& multipole_interaction_interface::cpu_launch_counter_non_rho() {
            static thread_local size_t cpu_launch_counter_non_rho_ = 0;
            return cpu_launch_counter_non_rho_;
        }
        size_t& multipole_interaction_interface::cuda_launch_counter_non_rho() {
            static thread_local size_t cuda_launch_counter_non_rho_ = 0;
            return cuda_launch_counter_non_rho_;
        }

        two_phase_stencil& multipole_interaction_interface::stencil() {
            static thread_local two_phase_stencil stencil_;    // = calculate_stencil();
            static thread_local bool initialized = false;
            if (!initialized) {
                stencil_ = calculate_stencil();
                initialized = true;
            }
            return stencil_;
        }
        std::vector<bool>& multipole_interaction_interface::stencil_masks() {
            static thread_local std::vector<bool> stencil_masks_;
            // calculate_stencil_masks(multipole_interaction_interface::stencil()).first;
            static thread_local bool initialized = false;
            if (!initialized) {
                stencil_masks_ =
                    calculate_stencil_masks(multipole_interaction_interface::stencil()).first;
                initialized = true;
            }
            return stencil_masks_;
        }
        std::vector<bool>& multipole_interaction_interface::inner_stencil_masks() {
            static thread_local std::vector<bool> inner_stencil_masks_;
            // calculate_stencil_masks(multipole_interaction_interface::stencil()).second;
            static thread_local bool initialized = false;
            if (!initialized) {
                inner_stencil_masks_ =
                    calculate_stencil_masks(multipole_interaction_interface::stencil()).second;
                initialized = true;
            }
            return inner_stencil_masks_;
        }

        multipole_interaction_interface::multipole_interaction_interface() {
            this->m2m_type = opts().multipole_host_kernel_type;
        }

        void multipole_interaction_interface::compute_multipole_interactions(
            std::vector<real>& monopoles, const multipole_field& M_ptr,
            const std::vector<std::shared_ptr<fmm_field<3>>>& com_ptr,
            std::vector<neighbor_gravity_type>& neighbors, gsolve_type type, real dx,
            std::array<bool, geo::direction::count()>& is_direction_empty,
            std::array<real, NDIM> xbase, const bool use_root_stencil) {
            if (type == RHO)
                cpu_launch_counter()++;
            else
                cpu_launch_counter_non_rho()++;

            if (m2m_type == interaction_host_kernel_type::VC) {
#ifdef OCTOTIGER_HAVE_VC    // kernel is only compiled with Vc
                auto& potential_expansions_SoA = grid_ptr->get_L();
                auto& angular_corrections_SoA = grid_ptr->get_L_c();

                multipole_cpu_kernel kernel;
                if (!use_root_stencil) {
                    fmm_field<1> local_monopoles(ENTRIES);
                    multipole_field local_expansions_SoA;
                    local_expansions_SoA.resize(ENTRIES + SOA_PADDING, M_ptr.components());
                    fmm_field<3> center_of_masses_SoA(ENTRIES + SOA_PADDING);
                    update_input(M_ptr, *com_ptr[0], neighbors, dx, xbase, local_monopoles.data(),
                        local_expansions_SoA.data(), center_of_masses_SoA.data(), *grid_ptr);
#ifdef HPX_HAVE_APEX
                    std::string kernel_name = "kernel multipole-rho vc";
                    if (type != RHO)
                        kernel_name = "kernel multipole-non-rho vc";
                    auto multipole_timer = apex::start(kernel_name);
#endif
                    kernel.apply_stencil_non_blocked(local_expansions_SoA, center_of_masses_SoA.data(),
                        potential_expansions_SoA, angular_corrections_SoA, local_monopoles.data(),
                        stencil_masks(), inner_stencil_masks(), type);
#ifdef HPX_HAVE_APEX
                    apex::stop(multipole_timer);
#endif
                } else {
#ifdef HPX_HAVE_APEX
                    std::string kernel_name = "kernel multipole-root-rho vc";
                    if (type != RHO)
                        kernel_name = "kernel multipole-root-non-rho vc";
                    auto multipole_timer = apex::start(kernel_name);
#endif
                    kernel.apply_stencil_root_non_blocked(M_ptr,
                        *com_ptr[0], potential_expansions_SoA, angular_corrections_SoA, inner_stencil_masks(), type);
#ifdef HPX_HAVE_APEX
                    apex::stop(multipole_timer);
#endif
                }
                octotiger::fmm::multipole_vc_cpu_subgrids_launched++;
#else    // should not happen - option gets already checked at application startup
                std::cerr << "Tried to call Vc kernel in non-Vc build!" << std::endl;
                abort();
#endif
            } else if (m2m_type == interaction_host_kernel_type::LEGACY) {
#ifdef HPX_HAVE_APEX
                std::string kernel_name = "kernel multipole-rho legacy";
                if (type != RHO)
                    kernel_name = "kernel multipole-non-rho legacy";
                auto multipole_timer = apex::start(kernel_name);
#endif
                // old-style interaction calculation
                // computes inner interactions
                grid_ptr->compute_interactions(type);
                // computes boundary interactions
                for (auto const& dir : geo::direction::full_set()) {
                    if (!is_direction_empty[dir]) {
                        neighbor_gravity_type& neighbor_data = neighbors[dir];
                        grid_ptr->compute_boundary_interactions(type, neighbor_data.direction,
                            neighbor_data.is_monopole, neighbor_data.data);
                    }
                }
                octotiger::fmm::multipole_legacy_cpu_subgrids_launched++;
#ifdef HPX_HAVE_APEX
                apex::stop(multipole_timer);
#endif
            }
        }
    }    // namespace multipole_interactions
}    // namespace fmm
}    // namespace octotiger

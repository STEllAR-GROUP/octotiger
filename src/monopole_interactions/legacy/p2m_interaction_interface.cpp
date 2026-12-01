//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "octotiger/monopole_interactions/legacy/p2m_interaction_interface.hpp"
#include "octotiger/common_kernel/fmm_results.hpp"
#include "octotiger/common_kernel/interactions_iterators.hpp"
#include "octotiger/monopole_interactions/legacy/p2m_cpu_kernel.hpp"
#include "octotiger/monopole_interactions/util/calculate_stencil.hpp"
#include "octotiger/options.hpp"
#include "octotiger/real.hpp"

#include <algorithm>
#include <array>
#include <vector>

#ifdef HPX_HAVE_APEX
#include <apex_api.hpp>
#endif
namespace octotiger {
namespace fmm {
    namespace monopole_interactions {

        std::vector<multiindex<>>& p2m_interaction_interface::stencil() {
            static thread_local std::vector<multiindex<>> stencil_;
            static thread_local bool initialized = false;
            if (!initialized) {
                stencil_ = calculate_stencil().first;
                initialized = true;
            }
            return stencil_;
        }
        std::vector<multiindex<>>& p2m_stencil() {
            static thread_local std::vector<multiindex<>> stencil_;
            static thread_local bool initialized = false;
            if (!initialized) {
                stencil_ = calculate_stencil().first;
                initialized = true;
            }
            return stencil_;
        }
        std::vector<bool>& p2m_stencil_masks() {
            static thread_local std::vector<bool> stencil_masks_;
            static thread_local bool initialized = false;
            if (!initialized) {
                stencil_masks_ = calculate_stencil_masks(p2m_stencil()).first;
                initialized = true;
            }
            return stencil_masks_;
        }

        p2m_interaction_interface::p2m_interaction_interface() {
            this->p2m_type = opts().monopole_host_kernel_type;
        }

        void p2m_interaction_interface::compute_p2m_interactions(std::vector<real>& monopoles,
            multipole_field& M_ptr,
            std::vector<std::shared_ptr<fmm_field<3>>>& com_ptr,
            std::vector<neighbor_gravity_type>& neighbors, gsolve_type type,
            std::array<bool, geo::direction::count()>& is_direction_empty) {
            if (opts().gravity_stf) {
                octotiger::fmm::monopole_interactions::compute_p2m_interactions_neighbors_only(
                    monopoles, com_ptr, neighbors, type, is_direction_empty, grid_ptr);
                return;
            }
            cpu_expansion_buffer_t local_expansions_staging_area;
            cpu_space_vector_buffer_t center_of_masses_staging_area;

            update_input(com_ptr, neighbors, type, local_expansions_staging_area,
                center_of_masses_staging_area);
            compute_interactions(type, is_direction_empty, neighbors, local_expansions_staging_area,
                center_of_masses_staging_area);
        }
        void compute_p2m_interactions_neighbors_only(const std::vector<real>& monopoles,
            std::vector<std::shared_ptr<fmm_field<3>>>& com_ptr,
            std::vector<neighbor_gravity_type>& neighbors, gsolve_type type,
            std::array<bool, geo::direction::count()>& is_direction_empty,
            std::shared_ptr<grid>& grid_ptr) {
            if (opts().monopole_host_kernel_type == interaction_host_kernel_type::LEGACY) {
#ifdef HPX_HAVE_APEX
                std::string kernel_name = "kernel p2m-rho legacy";
                if (type != RHO)
                    kernel_name = "kernel p2m-non-rho legacy";
                auto p2m_timer = apex::start(kernel_name);
#endif
                // waits for boundary data and then computes boundary interactions
                for (auto const& dir : geo::direction::full_set()) {
                    if (!is_direction_empty[dir]) {
                        neighbor_gravity_type& neighbor_data = neighbors[dir];
                        if (!neighbor_data.is_monopole) {
                            grid_ptr->compute_boundary_interactions(type, neighbor_data.direction,
                                neighbor_data.is_monopole, neighbor_data.data);
                        }
                    }
                }
#ifdef HPX_HAVE_APEX
                apex::stop(p2m_timer);
#endif
                return;
            }
#ifdef OCTOTIGER_HAVE_VC    // kernel is only compiled with Vc
            p2m_kernel kernel;
            const auto& centers = *com_ptr[0];
            p2m_result_buffer_t potential_expansions_SoA;
            cpu_angular_result_t angular_corrections_SoA;

            std::string kernel_name = "kernel p2m-rho vc";
            if (type != RHO)
                kernel_name = "kernel p2m-non-rho vc";

            for (const geo::direction& dir : geo::direction::full_set()) {
                neighbor_gravity_type& neighbor = neighbors[dir];
                if (!neighbor.is_monopole && neighbor.data.M) {
                    const auto start = get_padding_start_indices(dir);
                    const auto end = get_padding_end_indices(dir);
                    const auto shape = get_padding_real_size(dir);
                    const size_t cells = shape.x * shape.y * shape.z;
                    multipole_field moments;
                    moments.resize(cells, neighbor.data.M->components());
                    fmm_field<3> positions(cells);
                    stage_p2m_neighbor(dir, neighbor, *grid_ptr, moments.data(), positions.data(),
                        cells, shape.z, shape.y * shape.z);
#ifdef HPX_HAVE_APEX
                    auto p2m_timer = apex::start(kernel_name);
#endif
                    kernel.apply_stencil_neighbor(shape, start, end, moments, positions, centers,
                        potential_expansions_SoA, angular_corrections_SoA, p2m_stencil_masks(), type, dir);
#ifdef HPX_HAVE_APEX
                    apex::stop(p2m_timer);
#endif
                }
            }
            store_fmm_results<true, 4>(grid_ptr->get_L(), potential_expansions_SoA.get_pod(),
                INNER_CELLS + SOA_PADDING);
            if (type == RHO) {
                store_fmm_results<false, 3>(grid_ptr->get_L_c(), angular_corrections_SoA.get_pod(),
                    INNER_CELLS + SOA_PADDING);
            }
#endif
        }

        void p2m_interaction_interface::compute_interactions(gsolve_type type,
            std::array<bool, geo::direction::count()>& is_direction_empty,
            std::vector<neighbor_gravity_type>& all_neighbor_interaction_data,
            const cpu_expansion_buffer_t& local_expansions_staging_area,
            const cpu_space_vector_buffer_t& center_of_masses_staging_area) {
            if (p2m_type == interaction_host_kernel_type::VC) {
#ifdef OCTOTIGER_HAVE_VC    // kernel is only compiled with Vc
                if (multipole_neighbors_exist) {
                    p2m_kernel kernel;
                    p2m_result_buffer_t potential_expansions_SoA;
                    cpu_angular_result_t angular_corrections_SoA;
                    kernel.apply_stencil(local_expansions_staging_area,
                        center_of_masses_staging_area, potential_expansions_SoA,
                        angular_corrections_SoA, stencil(), type, x_skip, y_skip, z_skip);
                    store_fmm_results<true, 4>(grid_ptr->get_L(), potential_expansions_SoA.get_pod(),
                        INNER_CELLS + SOA_PADDING);
                    if (type == RHO) {
                        store_fmm_results<false, 3>(grid_ptr->get_L_c(), angular_corrections_SoA.get_pod(),
                            INNER_CELLS + SOA_PADDING);
                    }
                }
#else    // should not happen - option gets already checked at application startup
                std::cerr << "Tried to call Vc kernel in non-Vc build!" << std::endl;
                abort();
#endif
            } else if (p2m_type == interaction_host_kernel_type::LEGACY) {
                // waits for boundary data and then computes boundary interactions
                for (auto const& dir : geo::direction::full_set()) {
                    if (!is_direction_empty[dir]) {
                        neighbor_gravity_type& neighbor_data = all_neighbor_interaction_data[dir];
                        if (!neighbor_data.is_monopole) {
                            grid_ptr->compute_boundary_interactions(type, neighbor_data.direction,
                                neighbor_data.is_monopole, neighbor_data.data);
                        }
                    }
                }
            }
        }
    }    // namespace monopole_interactions
}    // namespace fmm
}    // namespace octotiger

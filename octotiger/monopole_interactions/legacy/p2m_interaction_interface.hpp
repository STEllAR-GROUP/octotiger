//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include "octotiger/common_kernel/interaction_constants.hpp"
#include "octotiger/common_kernel/interactions_iterators.hpp"
#include "octotiger/common_kernel/multiindex.hpp"
#include "octotiger/common_kernel/multipole_input.hpp"
#include "octotiger/config/export_definitions.hpp"
#include "octotiger/geometry.hpp"
#include "octotiger/grid.hpp"
#include "octotiger/interaction_types.hpp"
#include "octotiger/taylor.hpp"

#include <algorithm>
#include <array>
#include <memory>
#include <vector>

namespace octotiger {
namespace fmm {
    namespace monopole_interactions {

        /// The stencil is used to identify which neighbors to interact with
        static OCTOTIGER_EXPORT std::vector<multiindex<>>& p2m_stencil();
        /// Uses a cube with true/flags instead of the spherical multiindex stencil
        static OCTOTIGER_EXPORT std::vector<bool>& p2m_stencil_masks();
        void compute_p2m_interactions_neighbors_only(const std::vector<real>& monopoles,
            std::vector<std::shared_ptr<fmm_field<3>>>& com_ptr,
            std::vector<neighbor_gravity_type>& neighbors, gsolve_type type,
            std::array<bool, geo::direction::count()>& is_direction_empty,
            std::shared_ptr<grid>& grid_ptr);
        /// DEPRECATED! Interface for the monopole-multipole compute kernel
        class p2m_interaction_interface
        {
        public:
            p2m_interaction_interface();
            /// Accumulates monopole-multipole interactions into the grid expansions.
            void compute_p2m_interactions(std::vector<real>& monopoles,
                multipole_field& M_ptr,
                std::vector<std::shared_ptr<fmm_field<3>>>& com_ptr,
                std::vector<neighbor_gravity_type>& neighbors, gsolve_type type,
                std::array<bool, geo::direction::count()>& is_direction_empty);
            void compute_p2m_interactions_neighbors_only(const std::vector<real>& monopoles,
                multipole_field& M_ptr,
                std::vector<std::shared_ptr<fmm_field<3>>>& com_ptr,
                std::vector<neighbor_gravity_type>& neighbors, gsolve_type type,
                std::array<bool, geo::direction::count()>& is_direction_empty,
                std::shared_ptr<grid>& grid_ptr);
            /// Sets the grid pointer - usually only required once
            void set_grid_ptr(std::shared_ptr<grid> ptr) {
                grid_ptr = ptr;
            }

        public:
            /// The stencil is used to identify which neighbors to interact with
            static OCTOTIGER_EXPORT std::vector<multiindex<>>& stencil();

        protected:
            /// Assembles the padded stencil used by the older VC kernel.
            template <typename expansion_soa_container, typename masses_soa_container>
            void update_input(std::vector<std::shared_ptr<fmm_field<3>>>& com_ptr,
                std::vector<neighbor_gravity_type>& neighbors, gsolve_type type,
                expansion_soa_container& local_expansions_SoA,
                masses_soa_container& center_of_masses_SoA);
            void compute_interactions(gsolve_type type,
                std::array<bool, geo::direction::count()>& is_direction_empty,
                std::vector<neighbor_gravity_type>& all_neighbor_interaction_data,
                const cpu_expansion_buffer_t& local_expansions_staging_area,
                const cpu_space_vector_buffer_t& center_of_masses_staging_area);

        private:
            bool multipole_neighbors_exist;

            std::shared_ptr<grid> grid_ptr;
            interaction_host_kernel_type p2m_type;

            bool z_skip[3];
            bool y_skip[3][3];
            bool x_skip[3][3][3];
        };

        // Both a single neighbor slab and the full stencil use component planes.
        // The destination pitches distinguish their two spatial layouts.
        inline void stage_p2m_neighbor(const geo::direction& dir,
            const neighbor_gravity_type& neighbor, grid& target_grid, real* multipoles,
            real* centers, size_t stride, size_t row_pitch, size_t layer_pitch) {
            const auto start = get_padding_start_indices(dir);
            const auto shape = get_padding_real_size(dir);
            assert(!neighbor.is_monopole && neighbor.data.M && neighbor.data.x);
            const bool full = neighbor.data.M->size() == INNER_CELLS &&
                neighbor.data.x->size() == INNER_CELLS;
            for (int x = 0; x < shape.x; ++x) {
                for (int y = 0; y < shape.y; ++y) {
                    const size_t dest = x * layer_pitch + y * row_pitch;
                    if (full) {
                        const size_t first = to_inner_flat_index_not_padded(
                            multiindex<>(start.x + x, start.y + y, start.z));
                        copy_multipole_rows(*neighbor.data.M, first, shape.z, multipoles + dest, stride);
                        for (size_t c = 0; c < 3; ++c)
                            std::copy_n(neighbor.data.x->component(c) + first, shape.z,
                                centers + c * stride + dest);
                    } else {
                        for (size_t c = 0; c < neighbor.data.M->components(); ++c)
                            std::fill_n(multipoles + c * stride + dest, shape.z, 0.0);
                        for (size_t c = 0; c < 3; ++c)
                            std::fill_n(centers + c * stride + dest, shape.z, 0.0);
                    }
                }
            }
            if (full)
                return;

            const auto& list = target_grid.get_ilist_n_bnd(dir);
            assert(neighbor.data.M->size() == list.size() && neighbor.data.x->size() == list.size());
            for (size_t cell = 0; cell < list.size(); ++cell) {
                const auto pos = flat_index_to_multiindex_not_padded(list[cell].second);
                const size_t index = (pos.x - start.x) * layer_pitch +
                    (pos.y - start.y) * row_pitch + (pos.z - start.z);
                copy_multipole_rows(*neighbor.data.M, cell, 1, multipoles + index, stride);
                for (size_t c = 0; c < 3; ++c)
                    centers[c * stride + index] = (*neighbor.data.x)(c, cell);
            }
        }

        template <typename expansion_buffer, typename center_buffer>
        void update_neighbor_input(const geo::direction& dir, const neighbor_gravity_type& neighbor,
            expansion_buffer& multipoles, center_buffer& centers, std::shared_ptr<grid>& grid_ptr,
            size_t stride) {
            const auto shape = get_padding_real_size(dir);
            stage_p2m_neighbor(dir, neighbor, *grid_ptr, &multipoles[0], &centers[0],
                stride, shape.z, shape.y * shape.z);
        }

        // The global VC stencil also contains the leaf block's own centers.
        template <typename expansion_soa_container, typename masses_soa_container>
        void p2m_interaction_interface::update_input(std::vector<std::shared_ptr<fmm_field<3>>>& com_ptr,
            std::vector<neighbor_gravity_type>& neighbors, gsolve_type type,
            expansion_soa_container& local_expansions_SoA, masses_soa_container& center_of_masses_SoA) {
            constexpr size_t stride = ENTRIES + SOA_PADDING;
            for (size_t c = 0; c < 3; ++c) {
                for (size_t x = 0; x < INX; ++x) {
                    for (size_t y = 0; y < INX; ++y) {
                        const size_t dest = to_flat_index_padded(multiindex<>(x + INNER_CELLS_PADDING_DEPTH,
                            y + INNER_CELLS_PADDING_DEPTH, INNER_CELLS_PADDING_DEPTH));
                        std::copy_n(com_ptr[0]->component(c) + (x * INX + y) * INX, INX,
                            &center_of_masses_SoA[c * stride + dest]);
                    }
                }
            }
            // The local multipoles are zero in these freshly constructed stencil buffers.
            multipole_neighbors_exist = false;
            for (const auto& dir : geo::direction::full_set()) {
                const auto& neighbor = neighbors[dir];
                const bool empty = neighbor.is_monopole || !neighbor.data.M;
                x_skip[dir[0] + 1][dir[1] + 1][dir[2] + 1] = empty;
                multipole_neighbors_exist |= !empty;
                if (empty)
                    continue;
                const auto start = get_padding_start_indices(dir);
                const multiindex<> first(start.x + (1 + dir[0]) * INNER_CELLS_PADDING_DEPTH,
                    start.y + (1 + dir[1]) * INNER_CELLS_PADDING_DEPTH,
                    start.z + (1 + dir[2]) * INNER_CELLS_PADDING_DEPTH);
                const size_t offset = to_flat_index_padded(first);
                stage_p2m_neighbor(dir, neighbor, *grid_ptr, &local_expansions_SoA[offset],
                    &center_of_masses_SoA[offset], stride, PADDED_STRIDE, PADDED_STRIDE * PADDED_STRIDE);
            }
            x_skip[1][1][1] = true;
            for (size_t z = 0; z < 3; ++z) {
                z_skip[z] = true;
                for (size_t y = 0; y < 3; ++y) {
                    y_skip[z][y] = x_skip[z][y][0] && x_skip[z][y][1] && x_skip[z][y][2];
                    z_skip[z] = z_skip[z] && y_skip[z][y];
                }
            }
        }
    }    // namespace monopole_interactions
}    // namespace fmm
}    // namespace octotiger

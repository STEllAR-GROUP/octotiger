//  Copyright (c) 2019 AUTHORSoS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include "octotiger/common_kernel/interaction_constants.hpp"
#include "octotiger/common_kernel/interactions_iterators.hpp"
#include "octotiger/common_kernel/multiindex.hpp"
#include "octotiger/common_kernel/multipole_input.hpp"
#include "octotiger/fmm_field.hpp"
#include "octotiger/config/export_definitions.hpp"
#include "octotiger/geometry.hpp"
#include "octotiger/grid.hpp"
#include "octotiger/interaction_types.hpp"
#include "octotiger/taylor.hpp"

#include <algorithm>
#include <array>
#include <memory>
#include <vector>

#ifdef HPX_HAVE_APEX
#include <apex_api.hpp>
#endif
namespace octotiger {
namespace fmm {
    namespace multipole_interactions {

        /// Interface to the SoA FMM interaction kernels
        class multipole_interaction_interface
        {
        public:
            multipole_interaction_interface();
            /// Calculates FMM interactions and stores the results in L and L_c.
            void compute_multipole_interactions(std::vector<real>& monopoles,
                const multipole_field& M_ptr,
                const std::vector<std::shared_ptr<fmm_field<3>>>& com_ptr,
                std::vector<neighbor_gravity_type>& neighbors, gsolve_type type, real dx,
                std::array<bool, geo::direction::count()>& is_direction_empty,
                std::array<real, NDIM> xbase, const bool use_root_stencil);
            /// Sets the grid pointer - usually only required once
            void set_grid_ptr(std::shared_ptr<grid> ptr) {
                grid_ptr = ptr;
            }

        public:
            static OCTOTIGER_EXPORT size_t& cpu_launch_counter();
            static OCTOTIGER_EXPORT size_t& cuda_launch_counter();
            static OCTOTIGER_EXPORT size_t& cpu_launch_counter_non_rho();
            static OCTOTIGER_EXPORT size_t& cuda_launch_counter_non_rho();

        protected:
            std::shared_ptr<grid> grid_ptr;
            /// Selects the stencil or interaction-list kernel.
            interaction_host_kernel_type m2m_type;

        public:
            /// Stencil for stencil based FMM kernels
            static OCTOTIGER_EXPORT two_phase_stencil& stencil();
            static OCTOTIGER_EXPORT std::vector<bool>& stencil_masks();
            static OCTOTIGER_EXPORT std::vector<bool>& inner_stencil_masks();
        };

        // Assemble the padded non-root stencil a row at a time. Local blocks and
        // full neighbors have contiguous source rows. Remote neighbors may send
        // only cells on the interaction list, in that list's order.
        inline void update_input(const multipole_field& multipoles, const fmm_field<3>& centers,
            const std::vector<neighbor_gravity_type>& neighbors, real dx,
            const std::array<real, NDIM>& xbase, real* halo_monopoles,
            real* halo_multipoles, real* halo_centers, grid& owner) {
#ifdef HPX_HAVE_APEX
            auto timer = apex::start("multipole stencil halo");
#endif
            constexpr size_t stride = ENTRIES + SOA_PADDING;
            auto fill_region = [&](const geo::direction& dir, const multipole_field* moments,
                                   const fmm_field<3>* positions, const std::vector<real>* masses) {
                assert(!moments || moments->components() == multipoles.components());
                const bool full_moments = moments && moments->size() == INNER_CELLS &&
                    positions->size() == INNER_CELLS;
                const bool full_masses = masses && masses->size() == INNER_CELLS;
                const auto start = get_padding_start_indices(dir);
                const auto end = get_padding_end_indices(dir);
                const auto width = end.z - start.z;
                const multiindex<> offset((1 + dir[0]) * INX, (1 + dir[1]) * INX,
                    (1 + dir[2]) * INX);
                for (int x = start.x; x < end.x; ++x) {
                    for (int y = start.y; y < end.y; ++y) {
                        const multiindex<> row(x + offset.x, y + offset.y, start.z + offset.z);
                        const size_t dst = to_flat_index_padded(row);
                        const size_t src = to_inner_flat_index_not_padded(multiindex<>(x, y, start.z));
                        if (full_moments) {
                            copy_multipole_rows(*moments, src, width, halo_multipoles + dst, stride);
                        } else {
                            for (size_t c = 0; c < multipoles.components(); ++c)
                                std::fill_n(halo_multipoles + c * stride + dst, width, 0.0);
                        }
                        if (full_masses)
                            std::copy_n(masses->data() + src, width, halo_monopoles + dst);
                        else
                            std::fill_n(halo_monopoles + dst, width, 0.0);
                        if (masses) {
                            std::fill_n(halo_centers + dst, width, row.x * dx + xbase[0] - INX * dx);
                            std::fill_n(halo_centers + stride + dst, width,
                                row.y * dx + xbase[1] - INX * dx);
                            for (int z = 0; z < width; ++z)
                                halo_centers[2 * stride + dst + z] =
                                    (row.z + z) * dx + xbase[2] - INX * dx;
                        } else {
                            for (size_t c = 0; c < NDIM; ++c) {
                                auto* out = halo_centers + c * stride + dst;
                                if (full_moments)
                                    std::copy_n(positions->component(c) + src, width, out);
                                else
                                    std::fill_n(out, width, 0.0);
                            }
                        }
                    }
                }
                if ((moments && !full_moments) || (masses && !full_masses)) {
                    size_t src = 0;
                    for (const auto& interaction : owner.get_ilist_n_bnd(dir)) {
                        const auto cell = flat_index_to_multiindex_not_padded(interaction.second);
                        const size_t dst = to_flat_index_padded(multiindex<>(cell.x + offset.x,
                            cell.y + offset.y, cell.z + offset.z));
                        if (masses) {
                            halo_monopoles[dst] = (*masses)[src];
                        } else {
                            copy_multipole_rows(*moments, src, 1, halo_multipoles + dst, stride);
                            for (size_t c = 0; c < NDIM; ++c)
                                halo_centers[c * stride + dst] = (*positions)(c, src);
                        }
                        ++src;
                    }
                }
            };

            geo::direction center;
            center.set(0, 0, 0);
            fill_region(center, &multipoles, &centers, nullptr);
            for (const auto& dir : geo::direction::full_set()) {
                const auto& neighbor = neighbors[dir];
                if (neighbor.is_monopole)
                    fill_region(dir, nullptr, nullptr, neighbor.data.m.get());
                else
                    fill_region(dir, neighbor.data.M.get(), neighbor.data.x.get(), nullptr);
            }
#ifdef HPX_HAVE_APEX
            apex::stop(timer);
#endif
        }
    }    // namespace multipole_interactions
}    // namespace fmm
}    // namespace octotiger

//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#ifdef OCTOTIGER_HAVE_VC

#include "octotiger/monopole_interactions/legacy/p2p_cpu_kernel.hpp"
#include "octotiger/monopole_interactions/kernel/monopole_kernel_templates.hpp"

#include "octotiger/common_kernel/helper.hpp"
#include "octotiger/common_kernel/struct_of_array_data.hpp"

#include "octotiger/defs.hpp"
#include "octotiger/interaction_types.hpp"
#include "octotiger/options.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

namespace octotiger {
namespace fmm {
    namespace monopole_interactions {

        p2p_cpu_kernel::p2p_cpu_kernel()
          : theta_rec_squared(sqr(1.0 / opts().theta)) {
            for (size_t i = 0; i < m2m_int_vector::size(); i++) {
                offset_vector[i] = i;
            }
        }

        void p2p_cpu_kernel::apply_stencil(const cpu_monopole_buffer_t& local_expansions,
            fmm_field<20>& potential_expansions_SoA,
            const std::vector<bool>& stencil_masks, const std::vector<std::array<real, 4>>& four,
            real dx) {
            for (size_t i0 = 0; i0 < INNER_CELLS_PER_DIRECTION; i0++) {
                for (size_t i1 = 0; i1 < INNER_CELLS_PER_DIRECTION; i1 += 2) {
                    for (size_t z = 0; z < INX; z += m2m_vector::size()) {
                        // An incomplete final group overlaps the preceding one. Each group
                        // independently computes and assigns its full stencil result.
                        size_t i2 = z;
                        if constexpr (INX % m2m_vector::size() != 0) {
                            constexpr size_t last_group = INX >= m2m_vector::size() ?
                                INX - m2m_vector::size() : 0;
                            i2 = std::min(z, last_group);
                        }
                        const multiindex<> cell_index(i0 + INNER_CELLS_PADDING_DEPTH,
                            i1 + INNER_CELLS_PADDING_DEPTH, i2 + INNER_CELLS_PADDING_DEPTH);
                        // BUG: indexing has to be done with uint32_t because of Vc limitation
                        const int64_t cell_flat_index =
                            to_flat_index_padded(cell_index);    // iii0...
                        const multiindex<> cell_index_unpadded(i0, i1, i2);
                        const int64_t cell_flat_index_unpadded =
                            to_inner_flat_index_not_padded(cell_index_unpadded);

                        // indices on coarser level (for outer stencil boundary)
                        // implicitly broadcasts to vector
                        multiindex<m2m_int_vector> cell_index_coarse(cell_index);
                        for (size_t j = 0; j < m2m_int_vector::size(); j++) {
                            cell_index_coarse.z[j] += j;
                        }
                        // note that this is the same for groups of 2x2x2 elements
                        // -> maps to the same for some SIMD lanes
                        cell_index_coarse.transform_coarse();

                        this->cell_interactions(local_expansions, potential_expansions_SoA,
                            cell_index, cell_flat_index, cell_index_coarse, cell_index_unpadded,
                            cell_flat_index_unpadded, stencil_masks, four, 0, dx);
                    }
                }
            }
        }

        void p2p_cpu_kernel::cell_interactions(const cpu_monopole_buffer_t& __restrict__ mons,
            fmm_field<20>& __restrict__ potential_expansions_SoA,
            const multiindex<>& __restrict__ cell_index,
            const size_t cell_flat_index,    /// iii0
            const multiindex<m2m_int_vector>& __restrict__ cell_index_coarse,
            const multiindex<>& __restrict__ cell_index_unpadded,
            const size_t cell_flat_index_unpadded, const std::vector<bool>& __restrict__ stencil,
            const std::vector<std::array<real, 4>>& __restrict__ four_constants,
            const size_t outer_stencil_index, real dx) {
            const m2m_vector d_components[2] = {1.0 / dx, -1.0 / sqr(dx)};
            m2m_vector tmpstore1[4] = {0.0, 0.0, 0.0, 0.0};
            m2m_vector tmpstore2[4] = {0.0, 0.0, 0.0, 0.0};
            const auto load_masses = [](const real* p) {
                if constexpr (INX >= m2m_vector::size()) {
                    return m2m_vector(p);
                } else {
                    m2m_vector masses(0.0);
                    for (size_t lane = 0; lane < INX; ++lane)
                        masses[lane] = p[lane];
                    return masses;
                }
            };

            for (int stencil_x = STENCIL_MIN; stencil_x <= STENCIL_MAX; stencil_x++) {
                int x = stencil_x - STENCIL_MIN;
                for (int stencil_y = STENCIL_MIN; stencil_y <= STENCIL_MAX; stencil_y++) {
                    int y = stencil_y - STENCIL_MIN;
                    for (int stencil_z = STENCIL_MIN; stencil_z <= STENCIL_MAX; stencil_z++) {
                        const size_t index = x * STENCIL_INX * STENCIL_INX + y * STENCIL_INX +
                            (stencil_z - STENCIL_MIN);
                        if (!stencil[index]) {
                            continue;
                        }

                        const multiindex<> stencil_element(stencil_x, stencil_y, stencil_z);
                        const multiindex<> interaction_partner_index(
                            cell_index.x + stencil_element.x, cell_index.y + stencil_element.y,
                            cell_index.z + stencil_element.z);
                        const multiindex<> interaction_partner_index2(
                            cell_index.x + stencil_element.x, cell_index.y + stencil_element.y + 1,
                            cell_index.z + stencil_element.z);

                        const size_t interaction_partner_flat_index =
                            to_flat_index_padded(interaction_partner_index);    // iii1n
                        // if (vector_is_empty[interaction_partner_flat_index]) {
                        //     continue;
                        // }

                        // implicitly broadcasts to vector
                        multiindex<m2m_int_vector> interaction_partner_index_coarse(
                            interaction_partner_index);
                        multiindex<m2m_int_vector> interaction_partner_index_coarse2(
                            interaction_partner_index2);
                        interaction_partner_index_coarse.z += offset_vector;
                        interaction_partner_index_coarse2.z += offset_vector;
                        interaction_partner_index_coarse.transform_coarse();
                        interaction_partner_index_coarse2.transform_coarse();

                        m2m_int_vector theta_c_rec_squared_int =
                            detail::distance_squared_reciprocal(
                                cell_index_coarse, interaction_partner_index_coarse);
                        m2m_int_vector theta_c_rec_squared_int2 =
                            detail::distance_squared_reciprocal(
                                cell_index_coarse, interaction_partner_index_coarse2);

                        const m2m_vector theta_c_rec_squared =
                            Vc::simd_cast<m2m_vector>(theta_c_rec_squared_int);
                        const m2m_vector theta_c_rec_squared2 =
                            Vc::simd_cast<m2m_vector>(theta_c_rec_squared_int2);

                        const m2m_vector::mask_type mask = theta_rec_squared > theta_c_rec_squared;
                        const m2m_vector::mask_type mask2 =
                            theta_rec_squared > theta_c_rec_squared2;
                        if (Vc::none_of(mask) && Vc::none_of(mask2)) {
                            continue;
                        }
                        m2m_vector monopole;
                        Vc::where(mask, monopole) =
                            load_masses(mons.data() + interaction_partner_flat_index);
                        m2m_vector monopole2;
                        Vc::where(mask2, monopole2) = load_masses(
                            mons.data() + interaction_partner_flat_index + INX + 2 * STENCIL_MAX);

                        const m2m_vector four[4] = {four_constants[index][0],
                            four_constants[index][1], four_constants[index][2],
                            four_constants[index][3]};

                        compute_monopole_interaction<m2m_vector>(
                            monopole, tmpstore1, four, d_components);
                        compute_monopole_interaction<m2m_vector>(
                            monopole2, tmpstore2, four, d_components);
                    }
                }
            }

            for (size_t c = 0; c < 4; ++c) {
                real* first = potential_expansions_SoA.component(c) + cell_flat_index_unpadded;
                if constexpr (INX >= m2m_vector::size()) {
                    tmpstore1[c].store(first);
                    tmpstore2[c].store(first + INX);
                } else {
                    for (size_t lane = 0; lane < INX; ++lane) {
                        first[lane] = tmpstore1[c][lane];
                        first[INX + lane] = tmpstore2[c][lane];
                    }
                }
            }
        }
    }    // namespace monopole_interactions
}    // namespace fmm
}    // namespace octotiger

#endif

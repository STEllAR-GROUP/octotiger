//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once
// will be used as fallback in non-cuda compilations
#include "octotiger/monopole_interactions/legacy/monopole_interaction_interface.hpp"

#if defined(OCTOTIGER_HAVE_CUDA) || defined(OCTOTIGER_HAVE_HIP)
#include "octotiger/cuda_util/cuda_helper.hpp"
#include "octotiger/cuda_util/cuda_scheduler.hpp"

#include "octotiger/real.hpp"

#include <array>
#include <vector>

namespace octotiger {
namespace fmm {
    namespace monopole_interactions {
        /// Schedules leaf gravity kernels on the device and falls back to the CPU when busy.
        class cuda_monopole_interaction_interface : public monopole_interaction_interface
        {
        public:
            cuda_monopole_interaction_interface();
            /// Computes the leaf potential and its three derivatives.
            void compute_interactions(std::vector<real>& monopoles,
                std::vector<std::shared_ptr<fmm_field<3>>>& com_ptr,
                std::vector<neighbor_gravity_type>& neighbors, gsolve_type type, real dx,
                std::array<bool, geo::direction::count()>& is_direction_empty,
                std::shared_ptr<grid>& grid, const bool contains_multipole_neighbor);

        protected:
            real theta;
            /// Host-side pinned memory buffer for potential expansions results
            // struct_of_array_data<expansion, real, 20, INNER_CELLS, SOA_PADDING,
            //     std::vector<real, cuda_pinned_allocator<real>>>
            //     potential_expansions_SoA;
        };

    }    // namespace monopole_interactions
}    // namespace fmm
}    // namespace octotiger
#endif

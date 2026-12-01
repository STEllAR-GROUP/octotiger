//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once
#include "octotiger/multipole_interactions/legacy/multipole_interaction_interface.hpp"    // will be used as fallback in non-cuda compilations

#if defined(OCTOTIGER_HAVE_CUDA) || defined(OCTOTIGER_HAVE_HIP)
#include "octotiger/cuda_util/cuda_helper.hpp"
#include "octotiger/cuda_util/cuda_scheduler.hpp"

#include "octotiger/real.hpp"

#include <array>
#include <vector>

namespace octotiger {
namespace fmm {
    namespace multipole_interactions {
        /// Schedules the device stencil, falling back to the host when the device is busy.
        class cuda_multipole_interaction_interface : public multipole_interaction_interface
        {
        public:
            cuda_multipole_interaction_interface();
            /// Computes the interactions and updates the grid expansion and correction planes.
            void compute_multipole_interactions(std::vector<real>& monopoles,
                const multipole_field& M_ptr,
                const std::vector<std::shared_ptr<fmm_field<3>>>& com_ptr,
                std::vector<neighbor_gravity_type>& neighbors, gsolve_type type, real dx,
                std::array<bool, geo::direction::count()>& is_direction_empty,
                std::array<real, NDIM> xbase, const bool use_root_stencil);

        protected:
            real theta;
        };

    }    // namespace multipole_interactions
}    // namespace fmm
}    // namespace octotiger
#endif

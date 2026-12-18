// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/common_kernel/amr_gravity.hpp"

namespace octotiger::fmm::amr_gravity {

struct boundary_input {
    plan const *pairs;
    real const *packed_masses;
    bool target_is_fine;
};

OCTOTIGER_EXPORT void apply_boundaries(std::vector<boundary_input> const &inputs, real leaf_dx,
                                       std::vector<expansion> &local);

OCTOTIGER_EXPORT void clear_device_plans();

} // namespace octotiger::fmm::amr_gravity

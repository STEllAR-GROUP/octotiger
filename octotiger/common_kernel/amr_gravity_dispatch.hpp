// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/common_kernel/amr_gravity.hpp"

namespace octotiger::fmm::amr_gravity {

struct boundary_input {
    const plan* pairs;
    const real* packed_masses;
    bool target_is_fine;
};

OCTOTIGER_EXPORT void apply_boundaries(const std::vector<boundary_input>& inputs,
    real leaf_dx, fmm_field<20>& local);

OCTOTIGER_EXPORT void clear_device_plans();

} // namespace octotiger::fmm::amr_gravity

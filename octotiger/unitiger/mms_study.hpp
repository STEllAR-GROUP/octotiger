// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/mms_profile.hpp"
#include "octotiger/unitiger/reconstruction_scheme.hpp"
#include "octotiger/unitiger/riemann_solver.hpp"
#include "octotiger/unitiger/time_integrator.hpp"

#include <iosfwd>

namespace unitiger_mms {
void run_study(unitiger_riemann::solver selected, unitiger_reconstruction::scheme reconstruction,
        unitiger_time::integrator integrator, std::ostream& out, unitiger_reconstruction::simd_options simd = {},
        unitiger_mms::material eos = unitiger_mms::material::ideal);
}

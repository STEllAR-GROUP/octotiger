// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/convergence_report.hpp"

namespace unitiger_sod {

void run_study(unitiger_convergence::study experiment, unitiger_riemann::solver selected,
        unitiger_reconstruction::scheme reconstruction,
        unitiger_time::integrator integrator, std::ostream& out,
        unitiger_mms::material eos = unitiger_mms::material::ideal);

} // namespace unitiger_sod

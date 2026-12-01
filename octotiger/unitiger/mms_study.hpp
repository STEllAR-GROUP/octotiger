// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/reconstruction_scheme.hpp"
#include "octotiger/unitiger/riemann_solver.hpp"

#include <iosfwd>

namespace unitiger_mms {
void run_study(unitiger_riemann::solver selected, unitiger_reconstruction::scheme reconstruction, std::ostream& out);
}

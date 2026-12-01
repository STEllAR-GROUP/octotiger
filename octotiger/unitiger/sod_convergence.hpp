// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/riemann_solver.hpp"

#include <iosfwd>

namespace unitiger_sod {

void run_study(unitiger_riemann::solver selected, std::ostream& out);

} // namespace unitiger_sod

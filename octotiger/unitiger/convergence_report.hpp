// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/convergence_norms.hpp"
#include "octotiger/unitiger/riemann_solver.hpp"

#include <cstddef>
#include <iosfwd>

namespace unitiger_convergence {

enum class study { mms, sod };

void run(study experiment, unitiger_riemann::solver selected);
void write_error_table(std::ostream& out, const char* const* labels, const error_norms* errors,
        const error_norms* previous, std::size_t count);

} // namespace unitiger_convergence

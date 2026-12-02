// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/convergence_norms.hpp"
#include "octotiger/unitiger/mms_profile.hpp"
#include "octotiger/unitiger/reconstruction_scheme.hpp"
#include "octotiger/unitiger/riemann_solver.hpp"
#include "octotiger/unitiger/time_integrator.hpp"

#include <array>
#include <cstddef>
#include <iosfwd>

namespace unitiger_convergence {

inline constexpr double final_time = 1.0;
inline constexpr double rk3_cfl = 1.0/6.0;

enum class study { mms, sod, contact_discontinuity, contact_wave };

struct study_info {
    study experiment;
    const char* command;
    const char* title;
};

inline constexpr std::array<study_info,4> studies{{
    {study::mms, "mms", "manufactured-solution"},
    {study::sod, "sod-convergence", "Sod shock tube"},
    {study::contact_discontinuity, "contact-discontinuity", "moving contact discontinuity"},
    {study::contact_wave, "contact-wave", "sinusoidal contact wave"},
}};

void run(const study_info& study, unitiger_riemann::solver selected, unitiger_reconstruction::scheme reconstruction,
        unitiger_time::integrator integrator, unitiger_reconstruction::simd_options simd = {},
        unitiger_mms::material eos = unitiger_mms::material::ideal);
void write_error_table(std::ostream& out, const char* const* labels, const error_norms* errors,
        const error_norms* previous, std::size_t count);

} // namespace unitiger_convergence

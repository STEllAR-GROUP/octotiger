// Distributed under the Boost Software License, Version 1.0.
#pragma once

namespace octotiger::multigrid {

inline constexpr int default_boundary_multipole_degree = 8;
inline constexpr int max_boundary_multipole_degree = 15;

struct solve_options {
    // The root covers [-half_width, half_width]^3.
    double half_width = 1.0;
    double gravitational_constant = 1.0;
    int max_level = 0;
    int max_cycles = 1000;
    double relative_tolerance = 1.0e-10;
    double absolute_tolerance = 1.0e-12;
    // Highest spherical harmonic degree of the isolated boundary potential.
    int boundary_multipole_degree = default_boundary_multipole_degree;
    int spatial_order = 2;
    // H&M Eq. 13 evolves a cell-volume average of the potential.
    bool hanawa_mullen = false;
    bool cuda = false;
    // Permit signed density-like sources, e.g. the DG continuity residual.
    // Use the L1 source norm and expand isolated boundaries about the domain
    // origin so the potential operator remains linear as the source changes.
    bool signed_source = false;
};

} // namespace octotiger::multigrid

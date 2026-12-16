// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/config/export_definitions.hpp"
#include "octotiger/geometry.hpp"

#include <vector>

inline constexpr double shock_opacity = 3.115e-10 / 7.78e-10; // cm^2/g

OCTOTIGER_EXPORT std::vector<double> radiation_shock_init(double x, double y, double z, double dx);
OCTOTIGER_EXPORT void radiation_shock_hydro_boundary(std::vector<std::vector<real>>& U, geo::face face);
OCTOTIGER_EXPORT void radiation_shock_rad_boundary(std::vector<std::vector<real>>& U, geo::face face);

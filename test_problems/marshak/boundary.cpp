// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include <hpx/hpx_init.hpp>

#include "octotiger/grid.hpp"
#include "octotiger/options.hpp"
#include "octotiger/physcon.hpp"
#include "octotiger/problem.hpp"
#include "octotiger/radiation/rad_grid.hpp"

#include <cmath>
#include <iostream>
#include <limits>

namespace {
bool check_boundary(rad_grid& block, real time, real retard) {
    opts().clight_retard = retard;
    const real c = physcon().c;
    const real speed = c / retard;
    const auto analytic = marshak_wave_analytic(-opts().xscale, 0., 0., time);
    const real energy = analytic[opts().n_fields + rad_grid::er_i];
    const real flux = analytic[opts().n_fields + rad_grid::fx_i];
    const real incoming = c * energy + 2 * flux;

    // The inflow is planar even if the adjacent interior cell has transverse flux.
    block.set_field(0.1, rad_grid::fy_i, RAD_BW, RAD_BW, RAD_BW);
    block.set_field(0.2, rad_grid::fz_i, RAD_BW, RAD_BW, RAD_BW);
    block.set_physical_boundaries(geo::FXM, time);
    for (integer i = 0; i < RAD_BW; ++i) {
        const real e = block.get_field(rad_grid::er_i, i, RAD_BW, RAD_BW);
        const real f = block.get_field(rad_grid::fx_i, i, RAD_BW, RAD_BW);
        const real error = std::abs(c * e + 2 * f - incoming);
        const bool planar = block.get_field(rad_grid::fy_i, i, RAD_BW, RAD_BW) == 0 &&
            block.get_field(rad_grid::fz_i, i, RAD_BW, RAD_BW) == 0;
        if (!planar || !(e > 0 && f >= 0 && f <= speed * e) ||
            !(error <= 4 * std::numeric_limits<real>::epsilon() * incoming) ||
            (flux <= speed * energy && (e != energy || f != flux))) {
            std::cerr << "Invalid Marshak inflow at t=" << time << " speed=" << speed
                      << " E=" << e << " Fx=" << f << '\n';
            return false;
        }
    }
    return true;
}

bool check_initial_energy() {
    grid::set_fgamma(5. / 3.);
    const auto u = marshak_wave(0., 0., 0., 1.);
    const auto e = std::pow(u[tau_i], grid::get_fgamma());
    if (std::abs(e / u[egas_i] - 1.) > 1.e-13) {
        std::cerr << "Marshak dual energy disagrees with initial thermal energy\n";
        return false;
    }
    return true;
}

bool check_stage_times(rad_grid& block) {
    // Two consecutive substeps in a time-dependent part of the inflow.
    const real times[] = {0.05, 0.10, 0.075, 0.10, 0.15, 0.125};
    for (int i = 0; i != 6; ++i) {
        const real t = rad_grid::stage_time(0.05, 0.05, i / 3, i % 3);
        if (std::abs(t - times[i]) > 1.e-15 || !check_boundary(block, t, 1.)) {
            std::cerr << "Incorrect inflow at substage " << i << '\n';
            return false;
        }
    }
    return true;
}
}

int hpx_main() {
    opts().problem = MARSHAK;
    opts().xscale = 1.;
    opts().n_fields = spc_i + 1;
    physcon().c = 1.;
    rad_grid block(2. / INX);
    const bool ok = check_initial_energy() && check_stage_times(block) &&
        check_boundary(block, 0.002, 1.) &&
        check_boundary(block, 0.001, 1.) && check_boundary(block, 0.004, 2.) &&
        check_boundary(block, 0.2, 1.);
    hpx::finalize();
    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
    return hpx::init(argc, argv);
}

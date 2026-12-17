// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include <hpx/hpx_init.hpp>

#include "octotiger/grid.hpp"
#include "octotiger/radiation/cpu_kernel.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

namespace {
bool check_equilibrium() {
    physcon().c = 2.99792458e10;
    physcon().sigma = 5.67051e-5;
    real gas = 1;
    const real radiation = (4 * M_PI / physcon().c) * B_p(1., gas, 1.);
    const real dt = 1.e-12;
    const space_vector zero(0.);
    const auto state = octotiger::radiation::detail::implicit_radiation_step(
        radiation, gas, zero, zero, 1., 1., 0., 0., dt);
    if (state.first != radiation || gas != 1 || state.second[0] != 0 ||
        state.second[1] != 0 || state.second[2] != 0) {
        std::cerr << "Stiff equilibrium changed, gas=" << gas << " E=" << state.first << '\n';
        return false;
    }
    return true;
}

bool check_cold_absorption() {
    // In this stiff, static cell, E_final / E_initial is below machine
    // epsilon. Its LTE value is still well resolved in double precision.
    physcon().c = 2.99792458e10;
    physcon().sigma = 5.67051e-5;
    const real E0 = 75.;
    real gas = 1.e6;
    const real total = gas + E0;
    const space_vector zero(0.);
    const auto state = octotiger::radiation::detail::implicit_radiation_step(
        E0, gas, zero, zero, 1., 1., 0., 1., 2.5e-4);
    const real lte = 4. * M_PI * B_p(1., total, 1.) / physcon().c;
    if (!(std::abs(state.first / lte - 1.) < 1.e-12 &&
          std::abs(gas + state.first - total) < 1.e-14 * total)) {
        std::cerr << "Cold absorption E=" << state.first << " expected " << lte << '\n';
        return false;
    }
    return true;
}

bool check_elastic_recoil() {
    // Isolate the projection of a slightly super-streaming transport
    // state. With zero source interval, only kinetic energy should change
    // in the gas, even when that change exceeds the available heat.
    // E0 > 2 rho c^2 also makes the zero-energy endpoint inadmissible.
    const real c = physcon().c;
    const real rho = 6.e-14, E0 = 1.61e8, heat = 27.7;
    real gas = heat;
    space_vector beam(0.);
    beam[0] = 1.002 * c * E0;
    const auto state = octotiger::radiation::detail::implicit_radiation_step(
        E0, gas, beam, space_vector(0.), rho, 12./7., 0., 1., 0.);
    const real impulse = (beam[0] - state.second[0]) / (c * c);
    const real work = .5 * impulse * impulse / rho;
    if (!(work > heat && std::abs(gas - heat) < 1.e-7 &&
          std::abs((E0 - state.first) - work) < 1.e-7 &&
          std::abs(state.second[0] / (c * state.first) - 1.) < 1.e-14)) {
        std::cerr << "Elastic recoil work=" << work << " heat=" << gas << '\n';
        return false;
    }
    return true;
}

bool check_stiff_exchange() {
    // The root lies between adjacent representable values. No trial can
    // satisfy the residual tolerance, even with more bisection iterations.
    real accepted;
    octotiger::radiation::detail::solve_energy_exchange(1., 1., 1., [&](real de) {
        accepted = de;
        return 1.e20 * std::fma(3., de, -1.);
    });
    if (accepted != 1. / 3.) {
        std::cerr << "Wrong stiff trial accepted, dE=" << accepted << '\n';
        return false;
    }
    return true;
}

// Non-equilibrium mixed-frame four-force, He, Wibking & Krumholz (2024),
// eqs. 3-4. Use the full pressure tensor and independent, oblique v and F.
bool check_mixed_frame() {
    constexpr double c = 256., E0 = 1.;
    constexpr double v0[] = {1., -0.5, 0.25}, q0[] = {0.375, 0.25, -0.125}; // q = F/c
    constexpr double gas0 = 1. + 0.5 * (1. + 0.25 + 0.0625);
    physcon().c = c;
    physcon().sigma = c / 16.; // 4 pi B/c = T^4 / 4
    const double kr = kappa_R(1., 1., 1., 0., 0.), kp = kappa_p(1., 1., 1., 0., 0.);
    const double dt = 0.2 / (c * kr);
    rad_grid block(1.);
    std::vector<std::vector<safe_real>> fields(spc_i + 1);
    fields[spc_i].assign(H_N3, 1.);
    block.compute_mmw(fields);
    for (int i = RAD_BW; i < RAD_BW + INX; ++i)
        for (int j = RAD_BW; j < RAD_BW + INX; ++j)
            for (int k = RAD_BW; k < RAD_BW + INX; ++k) {
                block.set_field(E0, rad_grid::er_i, i, j, k);
                for (int d = 0; d < NDIM; ++d)
                    block.set_field(c * q0[d], rad_grid::fx_i + d, i, j, k);
            }
    std::vector<real> gas(H_N3, gas0), tau(H_N3, 1.);
    std::vector<real> sx(H_N3, v0[0]), sy(H_N3, v0[1]), sz(H_N3, v0[2]);
    block.rad_imp(gas, tau, sx, sy, sz, fields[spc_i], dt);

    constexpr int h = hindex(H_BW, H_BW, H_BW);
    const double E = block.get_field(rad_grid::er_i, RAD_BW, RAD_BW, RAD_BW);
    const double beta[] = {sx[h]/c, sy[h]/c, sz[h]/c};
    const double T = std::pow(tau[h], grid::get_fgamma()); // unit rho and mu
    double q[NDIM], q2 = 0., b2 = 0., bq = 0.;
    for (int d = 0; d < NDIM; ++d) {
        q[d] = block.get_field(rad_grid::fx_i + d, RAD_BW, RAD_BW, RAD_BW) / c;
        q2 += q[d]*q[d];
        b2 += beta[d]*beta[d];
        bq += beta[d]*q[d];
    }
    const double f2 = q2 / (E*E);
    if (!(kp > 3.*kr && E > 0. && E < 0.95 && f2 > 0. && f2 < 0.9)) return false;
    const double chi = (3. + 4.*f2) / (5. + 2.*std::sqrt(4. - 3.*f2));
    double Pb[NDIM], bPb = 0.;
    for (int d = 0; d < NDIM; ++d) {
        Pb[d] = 0.5 * E * ((1. - chi) * beta[d] + (3.*chi - 1.) * q[d] * bq / q2);
        bPb += beta[d] * Pb[d];
    }
    const double gamma = 1. + 0.5*b2;
    const double Ecom = (1. + b2) * (E - 2.*bq + bPb);
    const double exchange = kp * (Ecom - 0.25*T*T*T*T);
    const double dE = E - E0 + c*dt*gamma * (exchange + kr * (E - bq - Ecom));
    double dq2 = 0.;
    for (int d = 0; d < NDIM; ++d) {
        const double dq = q[d] - q0[d] + c*dt*gamma *
            (exchange * beta[d] + kr * (q[d] - Pb[d] - beta[d] * Ecom));
        dq2 += dq*dq;
    }
    // The energy root tolerates 1e-9. At this speed beta^4 < 5e-10,
    // well below the quadratic corrections in both source components.
    if (!(std::abs(dE) < 2.e-9 && std::sqrt(dq2) < 2.e-11)) {
        std::cerr << "Mixed-frame residuals dE=" << dE << " |dF|/c=" << std::sqrt(dq2) << '\n';
        return false;
    }
    return true;
}

bool check_momentum() {
    // Retardation changes the streaming speed, while the gas and radiation
    // exchange physical momentum F/c^2. Use nonzero drag on stationary gas.
    const real c = 2;
    physcon().c = c;
    physcon().sigma = 0.125;
    opts().clight_retard = 2;

    rad_grid block(1.);
    std::vector<std::vector<safe_real>> fields(opts().n_fields);
    fields[spc_i].assign(H_N3, 1.);
    block.compute_mmw(fields);
    const real E0 = 0.25, Fx0 = 0.125;
    for (int i = RAD_BW; i < RAD_NX - RAD_BW; ++i)
        for (int j = RAD_BW; j < RAD_NX - RAD_BW; ++j)
            for (int k = RAD_BW; k < RAD_NX - RAD_BW; ++k) {
                block.set_field(E0, rad_grid::er_i, i, j, k);
                block.set_field(Fx0, rad_grid::fx_i, i, j, k);
                block.set_field(0., rad_grid::fy_i, i, j, k);
                block.set_field(0., rad_grid::fz_i, i, j, k);
            }
    std::vector<real> gas(H_N3, 1.), tau(H_N3, 1.);
    std::vector<real> sx(H_N3, 0.), sy(H_N3, 0.), sz(H_N3, 0.);
    const real dt = 1. / (c * kappa_R(1., 1., 1., 0., 0.));
    block.rad_imp(gas, tau, sx, sy, sz, fields[spc_i], dt);

    const auto h = hindex(H_BW, H_BW, H_BW);
    const real E = block.get_field(rad_grid::er_i, RAD_BW, RAD_BW, RAD_BW);
    const real Fx = block.get_field(rad_grid::fx_i, RAD_BW, RAD_BW, RAD_BW);
    const real tol = 16 * std::numeric_limits<real>::epsilon();
    if (!(Fx > 0 && Fx < Fx0 && std::abs(sx[h] + (Fx - Fx0) / (c * c)) < tol &&
            std::abs(gas[h] + E - (1. + E0)) < tol)) {
        std::cerr << "Inconsistent source exchange, sx=" << sx[h] << " Fx=" << Fx
                  << " E=" << E << " gas=" << gas[h] << '\n';
        return false;
    }
    // A stronger energy mean absorbs this near-streaming beam faster
    // than the flux mean. Check both the bound and the gas recoil.
    opts().clight_retard = 1.;
    opts().Z[0] = 1.;
    physcon().sigma = 1.e-10;
    block.compute_mmw(fields);
    const real beam = 0.9 * c * E0;
    const real sub_dt = .1 / (c * kappa_R(1., 1., 1., 0., 1.));
    block.set_field(E0, rad_grid::er_i, RAD_BW, RAD_BW, RAD_BW);
    block.set_field(beam, rad_grid::fx_i, RAD_BW, RAD_BW, RAD_BW);
    gas[h] = tau[h] = 1.;
    sx[h] = 0.;
    block.rad_imp(gas, tau, sx, sy, sz, fields[spc_i], sub_dt);
    const real energy = block.get_field(rad_grid::er_i, RAD_BW, RAD_BW, RAD_BW);
    const real flux = block.get_field(rad_grid::fx_i, RAD_BW, RAD_BW, RAD_BW);
    if (!(energy > 0. && flux <= c * energy && flux > (1. - tol) * c * energy &&
            std::abs(sx[h] + (flux - beam) / (c * c)) < tol &&
            std::abs(gas[h] + energy - (1. + E0)) < tol &&
            std::abs(std::pow(tau[h], grid::get_fgamma()) + 0.5 * sx[h] * sx[h] - gas[h]) < tol)) {
        std::cerr << "Inconsistent limited source E=" << energy << " F=" << flux << '\n';
        return false;
    }
    return true;
}
}

int hpx_main(int argc, char** argv) {
    if (argc == 2) opts().rad_kernel = argv[1];
    opts().radiation = true;
    opts().problem = STAR;
    opts().eos = IDEAL;
    opts().code_to_g = opts().code_to_cm = opts().code_to_s = 1.;
    opts().clight_retard = 1.;
    opts().n_species = 1;
    opts().n_fields = spc_i + 1;
    opts().atomic_mass = {2.};
    opts().atomic_number = {1.};
    opts().X = {0.};
    opts().Z = {0.};
    opts().dual_energy_sw1 = 0.001;
    opts().dual_energy_sw2 = 0.1;
    // Choose T=1 at unit density, thermal energy density and molecular weight.
    grid::set_fgamma(1.5);
    physcon().mh = 2.;
    physcon().kb = 1.;
    const bool ok = check_equilibrium() && check_stiff_exchange() && check_mixed_frame() && check_momentum();
    physcon().kb = 1.380658e-16;
    physcon().mh = 1.6733e-24;
    grid::set_fgamma(5./3.);
    const bool cold = check_cold_absorption() && check_elastic_recoil();
    hpx::finalize();
    return ok && cold ? 0 : 1;
}

int main(int argc, char** argv) {
    return hpx::init(argc, argv);
}

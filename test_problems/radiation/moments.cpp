// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <vector>

#include "octotiger/grid.hpp"
#include "octotiger/radiation/opacities.hpp"
#include "octotiger/radiation/rad_grid.hpp"
#include "octotiger/unitiger/radiation/radiation_physics_impl.hpp"

namespace {
constexpr double c = 4.0;
constexpr double gamma_gas = 5.0 / 3.0;
int failures = 0;

void check(const char* quantity, double eta, double actual, double expected, double tolerance = 1e-11) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance * std::max(1.0, std::abs(expected))) {
        std::cerr << quantity << " at eta=" << eta << ": expected " << expected << ", got " << actual << '\n';
        ++failures;
    }
}

void check_faces(double eta) {
    using moments = radiation_physics<3>;
    constexpr double E = 2.0;
    constexpr double w = 0.375;
    std::array<double, 3> position{}, mesh_velocity{w, 0.0, 0.0};
    std::vector<double> state(moments::field_count(), 0.0), flux(moments::field_count());
    state[moments::er_i] = E;
    double am, ap;
    const double chat = eta * c;
    auto face = [&]() {
        moments::physical_flux<INX>(state, flux, 0, am, ap, position, mesh_velocity, c, chat);
    };

    face();
    check("isotropic energy flux", eta, flux[0], -w * E);
    check("isotropic pressure flux", eta, flux[1], c * chat * E / 3);
    check("isotropic left wave", eta, am, -chat / std::sqrt(3.0) - w);
    check("isotropic right wave", eta, ap, chat / std::sqrt(3.0) - w);

    // A radiation rest frame moving at c/2 along (3/5,4/5,0) gives
    // f=8/13, chi=7/13. Relativistic addition of its acoustic speed
    // c/sqrt(3) gives the two normal wave speeds (12 +/- sqrt(771))/55.
    state[1] = c * E * (8.0 / 13) * 0.6;
    state[2] = c * E * (8.0 / 13) * 0.8;
    face();
    check("oblique energy flux", eta, flux[0], eta * state[1] - w * E);
    check("oblique normal pressure flux", eta, flux[1], c * chat * E * (111.0 / 325) - w * state[1]);
    check("oblique transverse pressure flux", eta, flux[2], c * chat * E * (48.0 / 325) - w * state[2]);
    check("oblique left wave", eta, am, chat * (12 - std::sqrt(771.0)) / 55 - w);
    check("oblique right wave", eta, ap, chat * (12 + std::sqrt(771.0)) / 55 - w);

    // Reconstructed overshoots must also be limited in the state used by the HLL jump.
    state[1] = -2 * c * E;
    state[2] = 0.0;
    face();
    check("limited beam face state", eta, state[1], -c * E);
    check("limited beam energy flux", eta, flux[0], (-chat - w) * E);
    check("limited beam left wave", eta, am, -chat - w);
    check("limited beam right wave", eta, ap, -chat - w);
}

void check_beam(double eta) {
    rad_grid radiation(1.0);
    std::vector<std::vector<double>> position(3, std::vector<double>(H_N3));
    for (int i = 0; i < H_NX; ++i) {
        for (int j = 0; j < H_NX; ++j) {
            for (int k = 0; k < H_NX; ++k) {
                const auto index = hindex(i, j, k);
                position[0][index] = i;
                position[1][index] = j;
                position[2][index] = k;
            }
        }
    }
    radiation.set_X(position);
    constexpr double slope = 1.0 / 32;
    constexpr double dt = 0.03125;
    for (int i = 0; i < RAD_NX; ++i) {
        const double E = 2.0 + slope * i;
        for (int j = 0; j < RAD_NX; ++j) {
            for (int k = 0; k < RAD_NX; ++k) {
                radiation.set_field(E, rad_grid::er_i, i, j, k);
                radiation.set_field(c * E, rad_grid::fx_i, i, j, k);
                radiation.set_field(0.0, rad_grid::fy_i, i, j, k);
                radiation.set_field(0.0, rad_grid::fz_i, i, j, k);
                radiation.set_field(0.0, rad_grid::wx_i, i, j, k);
                radiation.set_field((k + H_BW - RAD_BW) * c * E, rad_grid::wy_i, i, j, k);
                radiation.set_field(-(j + H_BW - RAD_BW) * c * E, rad_grid::wz_i, i, j, k);
            }
        }
    }
    radiation.store();
    radiation.compute_flux(0.0);
    radiation.advance(dt, 1.0);
    const int mid = RAD_BW + INX / 2;
    const double expected = 2.0 + slope * (mid - eta * c * dt);
    check("translated beam energy", eta, radiation.get_field(rad_grid::er_i, mid, mid, mid), expected);
    check("translated beam flux", eta, radiation.get_field(rad_grid::fx_i, mid, mid, mid), c * expected);
}

void check_relaxation(double eta) {
    constexpr double rho = 1.0, thermal0 = 1.0, E0 = 2.0;
    constexpr std::array<double, 3> v0{0.25, -0.125, 0.0625};
    constexpr std::array<double, 3> F0{3.5, -1.0, 0.5};
    const double gas0 = thermal0 + 0.5 * rho * (v0[0] * v0[0] + v0[1] * v0[1] + v0[2] * v0[2]);
    const double kp = kappa_p(rho, thermal0, 0.5, 0, 0);
    const double kr = kappa_R(rho, thermal0, 0.5, 0, 0);
    const double dt = 0.6 / (c * kp);
    rad_grid radiation(1.0);
    std::vector<std::vector<double>> species(spc_i + 1);
    species[spc_i].assign(H_N3, rho);
    radiation.compute_mmw(species);
    for (int i = RAD_BW; i < RAD_BW + INX; ++i) {
        for (int j = RAD_BW; j < RAD_BW + INX; ++j) {
            for (int k = RAD_BW; k < RAD_BW + INX; ++k) {
                radiation.set_field(E0, rad_grid::er_i, i, j, k);
                for (int d = 0; d < 3; ++d) {
                    radiation.set_field(F0[d], rad_grid::fx_i + d, i, j, k);
                }
            }
        }
    }
    std::vector<double> density(H_N3, rho), gas(H_N3, gas0), tau(H_N3, std::pow(thermal0, 1 / gamma_gas));
    std::array<std::vector<double>, 3> mom;
    for (int d = 0; d < 3; ++d) {
        mom[d].assign(H_N3, rho * v0[d]);
    }
    radiation.rad_imp(gas, tau, mom[0], mom[1], mom[2], density, dt);

    const auto h = hindex(H_BW, H_BW, H_BW);
    const double E = radiation.get_field(rad_grid::er_i, RAD_BW, RAD_BW, RAD_BW);
    double thermal = gas[h], v_dot_F = 0.0;
    for (int d = 0; d < 3; ++d) {
        const double F = radiation.get_field(rad_grid::fx_i + d, RAD_BW, RAD_BW, RAD_BW);
        const double v = mom[d][h] / rho;
        thermal -= 0.5 * rho * v * v;
        v_dot_F += v * F;
        check("weighted total momentum", eta, mom[d][h] + F / (eta * c * c),
              rho * v0[d] + F0[d] / (eta * c * c));
        check("backward Euler flux exchange", eta, F - F0[d],
              eta * dt * c * kr * ((4.0 / 3) * E * v - F), 1e-9);
    }
    // With sigma=c/4 and rho=1 the non-Marshak emission law gives E_eq=e_th.
    check("weighted total energy", eta, gas[h] + E / eta, gas0 + E0 / eta);
    check("backward Euler energy exchange", eta, E - E0,
          eta * dt * (c * kp * (thermal - E) + (2 * kp - kr) * v_dot_F / c), 1e-8);
    check("thermal energy tracer", eta, std::pow(tau[h], gamma_gas), thermal);
}

void check_pd_ars(double eta, double courant) {
    // Constant Marshak opacity gives a linear exchange. Prescribe an outgoing face
    // flux proportional to E so the transport and source operators do not commute.
    opts().problem = MARSHAK;
    rad_grid radiation(1.0);
    constexpr double E0 = 2.0, e0 = 1.0;
    double const lambda = (1.0 + eta) * c * MARSHAK_OPAC;
    double const dt = 0.8 / lambda;
    constexpr std::array<double, 3> F0{0.6, -0.4, 0.2};
    double const drag = eta * c * MARSHAK_OPAC * dt;
    double const total = e0 + E0 / eta;
    auto const implicit_energy = [&](double E, double e, double h) {
        double const difference = (E - e) / (1.0 + lambda * h);
        return eta * (e + E / eta + difference) / (1.0 + eta);
    };
    double const transported = E0 * (1.0 - courant);
    double const E1 = implicit_energy(transported, e0, dt);
    double const gas_stage = e0 - 0.5 * (E1 - transported) / eta;
    double const E2 = implicit_energy(0.5 * (E0 + (1.0 - courant) * E1), gas_stage, 0.5 * dt);
    std::vector<double> face_flux(NRF);

    std::vector<std::vector<double>> species(spc_i + 1);
    species[spc_i].assign(H_N3, 1.0);
    radiation.compute_mmw(species);
    std::vector<double> density(H_N3, 1.0), gas(H_N3, e0), tau(H_N3, 1.0);
    std::vector<double> mx(H_N3), my(H_N3), mz(H_N3);
    for (int i = RAD_BW; i < RAD_BW + INX; ++i) {
        for (int j = RAD_BW; j < RAD_BW + INX; ++j) {
            for (int k = RAD_BW; k < RAD_BW + INX; ++k) {
                radiation.set_field(E0, rad_grid::er_i, i, j, k);
                for (int d = 0; d < 3; ++d) {
                    radiation.set_field(F0[d], rad_grid::fx_i + d, i, j, k);
                }
            }
        }
    }
    auto const h = hindex(H_BW, H_BW, H_BW);
    auto const rad_energy = [&]() { return radiation.get_field(rad_grid::er_i, RAD_BW, RAD_BW, RAD_BW); };
    int transports = 0, solves = 0;
    auto const prepare_flux = [&](double offset) {
        check("PD-ARS transport time", eta, offset / dt, transports);
        if (transports++ == 1) {
            check("PD-ARS radiation predictor", eta, rad_energy(), E1, 1e-8);
            check("PD-ARS gas corrector input", eta, gas[h], gas_stage, 1e-8);
        }
        face_flux[rad_grid::er_i] = courant * rad_energy() / dt;
        radiation.set_flux_restrict(face_flux, {RAD_BW + 1, RAD_BW, RAD_BW},
                                    {RAD_BW + 2, RAD_BW + 1, RAD_BW + 1}, geo::dimension(XDIM));
    };
    auto const source = [&](double stage_dt, bool predictor) {
        check("PD-ARS implicit weight", eta, stage_dt / dt, solves++ == 0 ? 1.0 : 0.5);
        radiation.rad_imp(gas, tau, mx, my, mz, density, stage_dt, predictor);
        for (int d = 0; d < 3; ++d) {
            double const F1 = F0[d] / (1.0 + drag);
            double const expected = predictor ? F1 : (F0[d] + F1) / (2.0 + drag);
            check("stationary Marshak flux", eta,
                  radiation.get_field(rad_grid::fx_i + d, RAD_BW, RAD_BW, RAD_BW), expected);
        }
        check("stationary Marshak gas momentum", eta, std::abs(mx[h]) + std::abs(my[h]) + std::abs(mz[h]), 0.0);
    };
    radiation.pd_ars_step(dt, prepare_flux, source);
    check("PD-ARS transport count", eta, transports, 2);
    check("PD-ARS source count", eta, solves, 2);
    check("PD-ARS final radiation", eta, rad_energy(), E2, 1e-8);
    check("PD-ARS conserved energy after transport", eta, gas[h] + rad_energy() / eta,
          total - 0.5 * courant * (E0 + E1) / eta, 1e-8);
    check("PD-ARS final tracer", eta, std::pow(tau[h], gamma_gas), gas[h]);
    opts().problem = RADIATION_TEST;
}

}

int main() {
    physcon().c = c;
    physcon().sigma = c / 4;
    grid::set_fgamma(gamma_gas);
    opts().problem = RADIATION_TEST;
    opts().eos = IDEAL;
    opts().dual_energy_sw1 = 1e-3;
    opts().dual_energy_sw2 = 1e-2;
    opts().n_species = 1;
    opts().atomic_number = {1};
    opts().atomic_mass = {1.0};
    opts().X = {0.0};
    opts().Z = {0.0};
    for (const double eta : {1.0, 0.25}) {
        opts().clight_rsla = 1 / eta;
        check_faces(eta);
        check_beam(eta);
        check_relaxation(eta);
        check_pd_ars(eta, 0.0);
        check_pd_ars(eta, 0.25);
    }
    return failures == 0 ? 0 : 1;
}

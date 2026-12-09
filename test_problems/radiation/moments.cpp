// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <vector>

#include "octotiger/grid.hpp"
#include "octotiger/radiation/grey_source.hpp"
#include "octotiger/radiation/opacities.hpp"
#include "octotiger/radiation/rad_grid.hpp"
#include "octotiger/radiation/transport.hpp"

namespace {
static_assert(NRF == 4);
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
    using namespace octotiger::radiation;
    constexpr double E = 2.0;
    constexpr double w = 0.375;
    const double chat = eta * c;
    moments prim{E, 0.0, 0.0, 0.0}, u, flux;
    auto speed = [&]() { return m1_physical_flux(prim, 0, c, chat, w, u, flux); };

    check("isotropic wave", eta, speed(), chat / std::sqrt(3.0));
    check("isotropic energy flux", eta, flux[0], -w * E);
    check("isotropic pressure flux", eta, flux[1], c * chat * E / 3);

    // A radiation rest frame moving at c/2 along (3/5,4/5,0) gives
    // f=8/13, chi=7/13 and Dxx=111/325.
    prim[1] = (8.0 / 13) * 0.6;
    prim[2] = (8.0 / 13) * 0.8;
    check("frozen oblique wave", eta, speed(), chat * std::sqrt(111.0 / 325));
    check("oblique energy flux", eta, flux[0], chat * E * prim[1] - w * E);
    check("oblique normal pressure flux", eta, flux[1], c * E * (chat * (111.0 / 325) - w * prim[1]));
    check("oblique transverse pressure flux", eta, flux[2], c * E * (chat * (48.0 / 325) - w * prim[2]));

    prim = {E, 0.0, 1.0, 0.0};
    check("transverse beam wave floor", eta, speed(), 0.1 * chat);
    check("transverse beam normal pressure", eta, flux[1], 0.0);

    // The left cell is isotropic, the right cell is streaming. Using both
    // sides' largest speed would give a different HLL jump.
    const moments left{1.0, 0.0, 0.0, 0.0}, right{E, -1.0, 0.0, 0.0};
    const double sl = -chat / std::sqrt(3.0) - w, sr = chat - w;
    const auto hll = m1_hll_flux(left, right, 0, c, chat, w);
    check("asymmetric HLL energy", eta, hll[0],
          (sr * (-w) - sl * (-chat - w) * E + sl * sr * (E - 1.0)) / (sr - sl));
    check("asymmetric HLL momentum", eta, hll[1],
          (sr * c * chat / 3 - sl * c * E * (chat + w) + sl * sr * (-c * E)) / (sr - sl));
}

void set_positions(rad_grid &radiation, double dx) {
    std::vector<std::vector<double>> position(3, std::vector<double>(H_N3));
    for (int i = 0; i < H_NX; ++i) {
        for (int j = 0; j < H_NX; ++j) {
            for (int k = 0; k < H_NX; ++k) {
                const auto index = hindex(i, j, k);
                position[0][index] = i * dx;
                position[1][index] = j * dx;
                position[2][index] = k * dx;
            }
        }
    }
    radiation.set_X(position);
}

void check_beam(double eta) {
    rad_grid radiation(1.0);
    set_positions(radiation, 1.0);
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
            }
        }
    }
    radiation.store();
    radiation.compute_flux(0.0);
    // Exactly streaming reconstructed states trigger the paired donor
    // fallback. A positive beam uses the *left cell* energy at this face.
    const int edge = RAD_BW + 1;
    const auto face = radiation.get_flux_restrict({edge, RAD_BW, RAD_BW},
                      {edge + 1, RAD_BW + 2, RAD_BW + 2}, geo::dimension(XDIM));
    check("streaming donor energy flux", eta, face[0], eta * c * (2.0 + slope * (edge - 1)));
    radiation.advance(dt, 1.0);
    const int mid = RAD_BW + INX / 2;
    const double expected = 2.0 + slope * (mid - eta * c * dt);
    check("translated beam energy", eta, radiation.get_field(rad_grid::er_i, mid, mid, mid), expected);
    check("translated beam flux", eta, radiation.get_field(rad_grid::fx_i, mid, mid, mid), c * expected);

    // Force an anomalous AMR face correction in one cell at each explicit
    // stage. The implicit step must receive realizable lab-frame moments.
    const std::array<integer, 3> lo{mid + 1, mid, mid}, hi{mid + 2, mid + 1, mid + 1};
    std::vector<double> corrected(NRF);
    for (double beta : {1.0, 0.5}) {
        radiation.restore();
        corrected = {0.0, 0.0, -300.0 / dt, -400.0 / dt};
        radiation.set_flux_restrict(corrected, lo, hi, geo::dimension(XDIM));
        radiation.advance(dt, beta);
        const double E = radiation.get_field(rad_grid::er_i, mid, mid, mid);
        const double Fx = radiation.get_field(rad_grid::fx_i, mid, mid, mid);
        const double Fy = radiation.get_field(rad_grid::fy_i, mid, mid, mid);
        const double Fz = radiation.get_field(rad_grid::fz_i, mid, mid, mid);
        check("projected transport flux", eta, std::hypot(Fx, Fy, Fz), c * E);
        check("projected flux direction", eta, Fy / Fz, 0.75);

        radiation.restore();
        corrected[0] = 100 / dt;
        radiation.set_flux_restrict(corrected, lo, hi, geo::dimension(XDIM));
        radiation.advance(dt, beta);
        for (int f = 0; f < NRF; ++f) {
            check("transport vacuum moments", eta, radiation.get_field(f, mid, mid, mid), 0.0);
        }
    }
}

void check_reconstruction(double eta) {
    const double chat = eta * c;
    const int edge = RAD_BW + INX / 2;
    rad_grid radiation(1.0);
    set_positions(radiation, 1.0);
    for (int dim = 0; dim < 3; ++dim) {
        // These cell averages of two monotone cubics reconstruct exactly at
        // x=0. The product E*f is not cubic, so reconstructing F fails here.
        for (int i = 0; i < RAD_NX; ++i) {
            for (int j = 0; j < RAD_NX; ++j) {
                for (int k = 0; k < RAD_NX; ++k) {
                    const int ijk[] = {i, j, k};
                    const double x = std::clamp(ijk[dim] - edge + 0.5, -4.5, 4.5);
                    const double cubic = x * (x * x + 0.25);
                    const double E = 3 + x / 32 + cubic / 1024;
                    const double f = 0.3 + x / 64 + cubic / 2048;
                    radiation.set_field(E, rad_grid::er_i, i, j, k);
                    for (int d = 0; d < 3; ++d) {
                        radiation.set_field(d == dim ? c * E * f : 0, rad_grid::fx_i + d, i, j, k);
                    }
                }
            }
        }
        constexpr double omega = 0.025;
        radiation.compute_flux(omega);
        std::array<integer, 3> lo{RAD_BW, RAD_BW, RAD_BW}, hi{RAD_BW + 2, RAD_BW + 2, RAD_BW + 2};
        lo[dim] = edge;
        hi[dim] = edge + 1;
        const auto face = radiation.get_flux_restrict(lo, hi, geo::dimension(dim));
        // Restriction averages the four fine faces, at transverse mean
        // coordinate H_BW+1/2 in both x and y.
        const double mesh_speed = (dim == XDIM ? -omega : dim == YDIM ? omega : 0.0) * (H_BW + 0.5);
        check("cubic primitive PPM moving face", eta, face[0], (chat * 0.3 - mesh_speed) * 3);
    }

    for (int i = 0; i < RAD_NX; ++i) {
        for (int j = 0; j < RAD_NX; ++j) {
            for (int k = 0; k < RAD_NX; ++k) {
                radiation.set_field(i == edge - 1 ? 3 : 1, rad_grid::er_i, i, j, k);
                for (int d = 0; d < 3; ++d) radiation.set_field(0, rad_grid::fx_i + d, i, j, k);
            }
        }
    }
    radiation.compute_flux(0.0);
    const auto face = radiation.get_flux_restrict({edge, RAD_BW, RAD_BW},
                      {edge + 1, RAD_BW + 2, RAD_BW + 2}, geo::dimension(XDIM));
    check("limited extremum energy flux", eta, face[0], chat / std::sqrt(3.0));
    check("limited extremum pressure flux", eta, face[1], 2 * c * chat / 3);
}

void check_thick_diffusion(double eta) {
    // One substep starting from an LTE linear energy gradient and zero flux.
    // dF/dt = -c*chat*grad(E)/3 - chat*kappa*F in the diffusion limit.
    opts().problem = MARSHAK;
    constexpr double dx = 100, slope = 1.0 / 32;
    const double dt = 0.2 * dx / (eta * c);
    const double optical_step = eta * c * MARSHAK_OPAC * dt;
    rad_grid radiation(dx);
    set_positions(radiation, dx);
    std::vector<std::vector<double>> species(spc_i + 1);
    species[spc_i].assign(H_N3, 1.0);
    radiation.compute_mmw(species);
    std::vector<double> density(H_N3, 1.0), gas(H_N3), tau(H_N3), mx(H_N3), my(H_N3), mz(H_N3);
    const auto profile = [&](int i) { return 2.0 + slope * (i - RAD_BW); };
    for (int i = 0; i < H_NX; ++i) {
        for (int j = 0; j < H_NX; ++j) {
            for (int k = 0; k < H_NX; ++k) {
                const auto h = hindex(i, j, k);
                gas[h] = profile(i + RAD_BW - H_BW);
                tau[h] = std::pow(gas[h], 1 / gamma_gas);
            }
        }
    }
    auto fill = [&](bool ghosts_only, double Fx) {
        for (int i = 0; i < RAD_NX; ++i) {
            for (int j = 0; j < RAD_NX; ++j) {
                for (int k = 0; k < RAD_NX; ++k) {
                    if (ghosts_only && i >= RAD_BW && i < RAD_BW + INX && j >= RAD_BW &&
                        j < RAD_BW + INX && k >= RAD_BW && k < RAD_BW + INX) continue;
                    radiation.set_field(profile(i), rad_grid::er_i, i, j, k);
                    radiation.set_field(Fx, rad_grid::fx_i, i, j, k);
                    radiation.set_field(0, rad_grid::fy_i, i, j, k);
                    radiation.set_field(0, rad_grid::fz_i, i, j, k);
                }
            }
        }
    };
    const int mid = RAD_BW + INX / 2;
    fill(false, 0.0);
    radiation.pd_ars_step(dt, [&](double offset) {
        if (offset > 0.0) fill(true, radiation.get_field(rad_grid::fx_i, mid, mid, mid));
        radiation.compute_flux(0.0);
    }, [&](double h, bool predictor) {
        radiation.rad_imp(gas, tau, mx, my, mz, density, h, predictor);
    });
    const double diffusion_flux = -c * slope / (3 * MARSHAK_OPAC * dx);
    const double flux_ratio = radiation.get_field(rad_grid::fx_i, mid, mid, mid) / diffusion_flux;
    check("thick LTE diffusion flux", eta, flux_ratio, optical_step / (1 + optical_step), 1e-8);
    check("thick LTE energy", eta, radiation.get_field(rad_grid::er_i, mid, mid, mid), profile(mid));
    opts().problem = RADIATION_TEST;
}

void check_relaxation(double eta, bool streaming) {
    constexpr double rho = 1.0;
    const double thermal0 = streaming ? 2e-4 : 1.0;
    const double E0 = streaming ? 2e-2 : 2.0;
    const std::array<double, 3> v0 = streaming ? std::array<double, 3>{} : std::array<double, 3>{0.25, -0.125, 0.0625};
    // The cold, nearly streaming case is outside the BE realizability cone
    // after selective absorption. The limiter must account for its recoil.
    const std::array<double, 3> F0 = streaming ? std::array<double, 3>{0.6 * 0.995 * c * E0, 0.8 * 0.995 * c * E0, 0.0}
                                               : std::array<double, 3>{3.5, -1.0, 0.5};
    const double gas0 = thermal0 + 0.5 * rho * (v0[0] * v0[0] + v0[1] * v0[1] + v0[2] * v0[2]);
    const double kp = kappa_p(rho, thermal0, 0.5, 0, 0);
    const double dt = (streaming ? 8.0 / eta : 0.6) / (c * kp);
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
    std::array<double, 3> b, q;
    double thermal = gas[h], b2 = 0.0, q2 = 0.0, bq = 0.0;
    for (int d = 0; d < 3; ++d) {
        const double F = radiation.get_field(rad_grid::fx_i + d, RAD_BW, RAD_BW, RAD_BW);
        b[d] = mom[d][h] / (rho * c);
        q[d] = F / c;
        thermal -= 0.5 * rho * c * c * b[d] * b[d];
        b2 += b[d] * b[d];
        q2 += q[d] * q[d];
        bq += b[d] * q[d];
        check("weighted total momentum", eta, mom[d][h] + F / (eta * c * c),
              rho * v0[d] + F0[d] / (eta * c * c));
    }

    check("weighted total energy", eta, gas[h] + E / eta, gas0 + E0 / eta);
    check("thermal energy tracer", eta, std::pow(tau[h], gamma_gas), thermal);
    if (streaming) {
        check("implicit streaming flux bound", eta, std::sqrt(q2) / E, 1.0);
        check("implicit streaming direction", eta, q[1] / q[0], 4.0 / 3);
        return;
    }
    // Independent evaluation of the mixed-frame four-force (He et al.
    // 2024, equations 3-4). The chosen units give aT^4 = thermal at rho=1.
    const double f2 = q2 / (E * E);
    const double chi = (3 + 4 * f2) / (5 + 2 * std::sqrt(4 - 3 * f2));
    const double p = kappa_p(rho, thermal, 0.5, 0, 0);
    const double r = kappa_R(rho, thermal, 0.5, 0, 0);
    double bDb = 0.0;
    for (int d = 0; d < 3; ++d) {
        const double Db = 0.5 * (1 - chi) * b[d] + 0.5 * (3 * chi - 1) * q[d] * bq / q2;
        bDb += b[d] * Db;
        const double dq = -r * q[d] * (1 + b2 / 2) + p * thermal * b[d]
                        + r * E * Db + (r - p) * (E - 2 * bq) * b[d];
        check("mixed-frame flux residual", eta, q[d] - F0[d] / c, eta * c * dt * dq, 1e-9);
    }
    const double dE = p * (thermal - E) * (1 + b2 / 2) + (2 * p - r) * bq
                    + (r - p) * E * (b2 + bDb);
    check("mixed-frame energy residual", eta, E - E0, eta * c * dt * dE, 1e-9);
}

void check_cold_scattering_source() {
    using namespace octotiger::radiation::detail;
    constexpr double initial_thermal = 1e-9;
    const auto opacity = [](double thermal) {
        const double planck = 3e-7 * std::pow(thermal / initial_thermal, -0.875);
        return std::array<double, 2>{planck, 0.002 + planck / 30.0};
    };
    const auto result = grey_source_step(0.01, initial_thermal, {0.002, 0.004, 0.0001},
        {0.004, -0.019, 0.014}, 180000.0, opacity);
    // Independent 60-digit solve of the four backward-Euler moment equations.
    check("cold scattering thermal ratio", 1.0, result.thermal / initial_thermal, 2.525559919762435);
    check("cold scattering radiation energy", 1.0, result.radiation, 0.01000014689455711);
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
    check_cold_scattering_source();
    for (const double eta : {1.0, 0.25}) {
        opts().clight_rsla = 1 / eta;
        check_faces(eta);
        check_beam(eta);
        check_reconstruction(eta);
        check_relaxation(eta, false);
        check_relaxation(eta, true);
        check_thick_diffusion(eta);
        check_pd_ars(eta, 0.0);
        check_pd_ars(eta, 0.25);
    }
    return failures == 0 ? 0 : 1;
}

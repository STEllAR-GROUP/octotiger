// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include <hpx/hpx_init.hpp>

#include "octotiger/grid.hpp"
#include "octotiger/radiation/cpu_kernel.hpp"

#include <array>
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

// A direct E - R/R' rounds to zero. The solution is more than 20
// decades below the incident energy, even at the post-absorption heat.
bool check_deep_absorption() {
    namespace src = octotiger::radiation::source;
    constexpr src::constants pc{1., 1.e-6, false};
    const double a[src::inputs] = {1.e-6, 0., 0., 0., 0., 0., 0.,
        1.e-6, 1.e26, 1.e26, 1., 1., 1.};
    src::trial<double> state;
    const double E = src::solve(a, pc, state);
    const double total = a[src::energy] + a[src::heat];
    const double expected = (a[src::energy] +
        a[src::kp] * pc.emission * std::pow(total, 4)) / (1. + a[src::kp]);
    if (!(state.converged && std::abs(E / expected - 1.) < 1.e-12 &&
          state.internal == total)) {
        std::cerr << "Deep absorption E=" << E << " expected " << expected << '\n';
        return false;
    }
    return true;
}

// The prescribed Marshak emission is linear in heat. For this cell the
// residual reduces to 3E - 5 + beta^2/2 - beta*q (see REFERENCE.md).
bool check_marshak_source() {
    namespace src = octotiger::radiation::source;
    constexpr src::constants pc{1., 1., true};
    const double a[src::inputs] = {2., 0.2, 0., 0., 0., 0., 0.,
        1., 1., 1., 1., 1., 1.};
    src::trial<double> state;
    double jac;
    const double E = a[src::energy];
    src::residual(a, pc, E, state, &jac);
    const double den = 2. + (4. / 3.) * E;
    const double beta = a[src::fx] / den;
    const double dq = (4. / 3.) * beta / den;
    const double exact = 3. + (a[src::fx] - 3. * beta) * dq;
    const double result = src::solve(a, pc, state);
    if (!(std::abs(jac - exact) < 1.e-14 && std::abs(result - 1.6687020900921371) < 1.e-12)) {
        std::cerr << "Marshak Jacobian=" << jac << " solution=" << result << '\n';
        return false;
    }
    return true;
}

// Use non-unit scales and an oblique velocity and flux. Each residual
// evaluation solves momentum again, including both finite-difference probes.
bool check_source_jacobian(double f, double thermal, double kP, double kF) {
    namespace src = octotiger::radiation::source;
    constexpr double E0 = 0.0625, h = 1.e-5 * E0;
    constexpr src::constants pc{2. * M_PI, 0.025 / M_PI, false};
    const double a[src::inputs] = {E0, 0.8*f*E0, 0.48*f*E0, -0.36*f*E0,
        0.05, 0.0125, -0.03, thermal, kP, kF, 0.8, 3.2, 2.};
    src::trial<double> ref, result;
    bool ok = true;
    const auto evaluate = [&](double E, double* derivative = nullptr) {
        const double r = src::residual<64>(a, pc, E, ref, derivative);
        ok = ok && ref.converged && std::isfinite(r);
        return r;
    };
    for (double E : {E0, 1.1 * E0}) {
        double jac;
        evaluate(E, &jac);
        const double left = evaluate(E - h);
        const double right = evaluate(E + h);
        const double fd = (right - left) / (2. * h);
        if (!(ok && std::abs(jac - fd) < 2.e-8 * std::abs(fd))) {
            std::cerr << "Source Jacobian f=" << f << " E=" << E
                      << " analytic=" << jac << " centered=" << fd << '\n';
            return false;
        }
    }

    // Use a fixed reference interval independent of the production bracket.
    double lo = (f > 0.99 ? 0.995 : 0.5) * E0, hi = 1.5 * E0;
    if (!(evaluate(lo) < 0. && evaluate(hi) > 0.)) return false;
    for (int i = 0; i < 40; ++i) {
        const double mid = 0.5 * (lo + hi);
        if (evaluate(mid) < 0.) lo = mid;
        else hi = mid;
    }
    const double expected = 0.5 * (lo + hi);
    evaluate(expected);
    // Also exhaust the Newton budget deliberately. Both early and
    // partially refined brackets must give the same coupled state.
    const auto check = [&](double E) {
        constexpr double tol = 2.e-9 * E0;
        ok = ok && result.converged && std::abs(E - expected) < tol &&
            std::abs(result.internal - ref.internal) < tol;
        for (int d = 0; d < NDIM; ++d)
            ok = ok && std::abs(result.F[d] - ref.F[d]) < tol;
        if (!ok) std::cerr << "Source solution f=" << f << " E=" << E
                           << " bisection=" << expected << '\n';
    };
    check(src::solve(a, pc, result));
    check(src::solve<64, 1>(a, pc, result));
    check(src::solve<64, 0>(a, pc, result));
    return ok;
}

using Vector = std::array<double, NDIM>;

void set_uniform_radiation(rad_grid& block, double E, const Vector& flux) {
    for (int i = RAD_BW; i < RAD_BW + INX; ++i)
        for (int j = RAD_BW; j < RAD_BW + INX; ++j)
            for (int k = RAD_BW; k < RAD_BW + INX; ++k) {
                block.set_field(E, rad_grid::er_i, i, j, k);
                for (int d = 0; d < NDIM; ++d)
                    block.set_field(flux[d], rad_grid::fx_i + d, i, j, k);
            }
}

double dot(const Vector& a, const Vector& b) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

// Directly contract the M1 pressure tensor with beta, independent of
// the solver's factorization. Here q = F/c.
Vector pressure_beta(double E, const Vector& q, const Vector& beta) {
    const double q2 = dot(q, q), f2 = q2 / (E*E);
    const double chi = (3. + 4.*f2) / (5. + 2.*std::sqrt(4. - 3.*f2));
    Vector Pb;
    for (int d = 0; d < NDIM; ++d)
        Pb[d] = 0.5 * E * ((1. - chi) * beta[d] + (3.*chi - 1.) * q[d] * dot(beta, q) / q2);
    return Pb;
}

// Non-equilibrium mixed-frame four-force, He, Wibking & Krumholz (2024),
// eqs. 3-4. Check an oblique flux and a saturated moving beam.
bool check_mixed_frame(const Vector& q0) {
    constexpr double c = 256., E0 = 1.;
    constexpr Vector v0 = {1., -0.5, 0.25}, b0 = {v0[0]/c, v0[1]/c, v0[2]/c};
    constexpr double gas0 = 1. + 0.5 * (1. + 0.25 + 0.0625);
    physcon().c = c;
    physcon().sigma = c / 16.; // 4 pi B/c = T^4 / 4
    const double kr = kappa_R(1., 1., 1., 0., 0.), kp = kappa_p(1., 1., 1., 0., 0.);
    const double dt = 0.2 / (c * kr);
    // In the fluid frame the four-vector gamma (E - beta.q, q - P beta)
    // is (J, H/c). Its invariant norm gives the incident flux factor.
    const Vector Pb0 = pressure_beta(E0, q0, b0);
    const double g2 = 1. / (1. - dot(b0, b0)), bq0 = dot(b0, q0);
    const double J = g2 * (E0 - 2.*bq0 + dot(b0, Pb0));
    double norm = -(E0 - bq0)*(E0 - bq0);
    for (int d = 0; d < NDIM; ++d) norm += (q0[d] - Pb0[d])*(q0[d] - Pb0[d]);
    const double f0 = std::sqrt(1. + g2 * norm / (J*J));
    // The bound is active in both cases. Scattering at T=1 is negligible.
    const double kf = kp * f0 * (1. - 0.25 / J);
    if (!(kf > kr)) return false;
    rad_grid block(1.);
    std::vector<std::vector<safe_real>> fields(spc_i + 1);
    fields[spc_i].assign(H_N3, 1.);
    block.compute_mmw(fields);
    set_uniform_radiation(block, E0, {c*q0[0], c*q0[1], c*q0[2]});
    std::vector<real> gas(H_N3, gas0), tau(H_N3, 1.);
    std::vector<real> sx(H_N3, v0[0]), sy(H_N3, v0[1]), sz(H_N3, v0[2]);
    block.rad_imp(gas, tau, sx, sy, sz, fields[spc_i], dt);

    constexpr int h = hindex(H_BW, H_BW, H_BW);
    const double E = block.get_field(rad_grid::er_i, RAD_BW, RAD_BW, RAD_BW);
    const Vector beta = {sx[h]/c, sy[h]/c, sz[h]/c};
    const double T = std::pow(tau[h], grid::get_fgamma()); // unit rho and mu
    Vector q;
    for (int d = 0; d < NDIM; ++d) {
        q[d] = block.get_field(rad_grid::fx_i + d, RAD_BW, RAD_BW, RAD_BW) / c;
        if (!(std::abs(c*beta[d] - v0[d] + (q[d] - q0[d])/c) < 1.e-14)) return false;
    }
    const double b2 = dot(beta, beta), bq = dot(beta, q), f2 = dot(q, q) / (E*E);
    if (!(E > 0. && E < 0.95 && f2 > 0. && f2 < 1. &&
          std::abs(gas[h] + E - gas0 - E0) < 1.e-14)) return false;
    const Vector Pb = pressure_beta(E, q, beta);
    const double bPb = dot(beta, Pb);
    const double gamma = 1. + 0.5*b2;
    const double Ecom = (1. + b2) * (E - 2.*bq + bPb);
    const double exchange = kp * (Ecom - 0.25*T*T*T*T);
    const double dE = E - E0 + c*dt*gamma * (exchange + kf * (E - bq - Ecom));
    double dq2 = 0.;
    for (int d = 0; d < NDIM; ++d) {
        const double dq = q[d] - q0[d] + c*dt*gamma *
            (exchange * beta[d] + kf * (q[d] - Pb[d] - beta[d] * Ecom));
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
    set_uniform_radiation(block, E0, {Fx0, 0., 0.});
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
    opts().clight_retard = 1.;
    return true;
}

// At rest with negligible acceleration the source is backward Euler in
// E and F. The gas heats up, so use T_out for emission but T_in for the
// flux opacity. A post-solve clip would give f=1 for the cold f=0.8 case.
bool check_beam(double f, double B_over_E, double depth, double T0 = 1.) {
    constexpr double c = 0x1p16, E0 = 1. / c; // E0/(rho c^2) = 2^-48
    physcon().c = c;
    physcon().mh = 2. * T0;
    physcon().sigma = 0.25 * B_over_E / (T0*T0*T0*T0);
    opts().Z[0] = 1.;
    const double kr = kappa_R(1., 1., 1., 0., 1.);
    const double kP = depth * kappa_p(1., 1., 1., 0., 1.) / kr;
    // The hot case has comparable scattering and Rosseland absorption.
    // Even when the bound dominates, scattering must still add to drag.
    const double scatter = 0.2 * T0*T0 / ((T0*T0 + 2.7e11) * (1. + std::pow(T0 / 4.5e8, 0.86)));
    const double kF = kP * f * (1. - B_over_E) + depth * scatter / kr;
    if (depth > 0. && !(kF > depth)) return false;
    rad_grid block(1.);
    std::vector<std::vector<safe_real>> fields(spc_i + 1);
    fields[spc_i].assign(H_N3, 1.);
    block.compute_mmw(fields);
    set_uniform_radiation(block, E0, {f, 0., 0.});
    std::vector<real> gas(H_N3, 1.), tau(H_N3, 1.);
    std::vector<real> sx(H_N3, 0.), sy(H_N3, 0.), sz(H_N3, 0.);
    block.rad_imp(gas, tau, sx, sy, sz, fields[spc_i], depth / (c * kr));
    constexpr int h = hindex(H_BW, H_BW, H_BW);
    const real energy = block.get_field(rad_grid::er_i, RAD_BW, RAD_BW, RAD_BW);
    const real flux = block.get_field(rad_grid::fx_i, RAD_BW, RAD_BW, RAD_BW);
    const double t = std::pow(tau[h], grid::get_fgamma()); // T_out/T_in = heat_out
    const double expected = E0 * (1. + kP * B_over_E * t*t*t*t) / (1. + kP);
    if (!(energy > 0. && flux <= c * energy &&
          std::abs(energy / expected - 1.) < 2.e-9 &&
          std::abs(flux * (1. + kF) / f - 1.) < 2.e-9 &&
          std::abs(sx[h] * (c*c) + flux - f) < 1.e-14 &&
          std::abs(gas[h] + energy - (1. + E0)) < 1.e-14 &&
          std::abs(t + 0.5 * sx[h] * sx[h] - gas[h]) < 1.e-14 &&
          (depth != 0. || (energy == E0 && flux == f && sx[h] == 0. && gas[h] == 1.)))) {
        std::cerr << "Beam f=" << f << " B/E=" << B_over_E << " depth=" << depth
                  << " E=" << energy << " F=" << flux << " expected " << expected << ' ' << f/(1. + kF) << '\n';
        return false;
    }
    return true;
}

// For this moving absorber the incident comoving flux factor is 0.389.
// Freezing the corresponding lower bound gives |F_out|/(c E_out) ~ 1.005.
// Check the retry against the full absorption force in both equations.
bool check_moving_absorber() {
    constexpr double c = 256., v0 = 0.01 * c, E0 = 1., q0 = 0.4 * E0, kP = 1000.;
    constexpr double gas0 = 1. + 0.5 * v0 * v0;
    physcon().c = c;
    physcon().mh = 2.;
    physcon().sigma = 0.;
    opts().Z[0] = 1.;
    const double dt = kP / (c * kappa_p(1., 1., 1., 0., 1.));
    rad_grid block(1.);
    std::vector<std::vector<safe_real>> fields(spc_i + 1);
    fields[spc_i].assign(H_N3, 1.);
    block.compute_mmw(fields);
    set_uniform_radiation(block, E0, {c*q0, 0., 0.});
    std::vector<real> gas(H_N3, gas0), tau(H_N3, 1.);
    std::vector<real> sx(H_N3, v0), sy(H_N3, 0.), sz(H_N3, 0.);
    block.rad_imp(gas, tau, sx, sy, sz, fields[spc_i], dt);

    constexpr int h = hindex(H_BW, H_BW, H_BW);
    const double E = block.get_field(rad_grid::er_i, RAD_BW, RAD_BW, RAD_BW);
    const double q = block.get_field(rad_grid::fx_i, RAD_BW, RAD_BW, RAD_BW) / c;
    if (!(q > 0. && q < E && sy[h] == 0. && sz[h] == 0. &&
          block.get_field(rad_grid::fy_i, RAD_BW, RAD_BW, RAD_BW) == 0. &&
          block.get_field(rad_grid::fz_i, RAD_BW, RAD_BW, RAD_BW) == 0.)) {
        std::cerr << "Invalid moving absorption state E=" << E << " F_x/c=" << q << '\n';
        return false;
    }
    const double beta = sx[h] / c, gamma = 1. + 0.5 * beta * beta;
    // At T_in=1 scattering is negligible. With kF=kP and B=0 the
    // comoving energy terms cancel out of the mixed-frame four-force.
    const double Pb = pressure_beta(E, {q, 0., 0.}, {beta, 0., 0.})[0];
    const double dE = E - E0 + gamma * kP * (E - beta*q);
    const double dq = q - q0 + gamma * kP * (q - Pb);
    const double heat = std::pow(tau[h], grid::get_fgamma());
    if (!(heat > 0. && std::abs(dE) < 2.e-9 && std::abs(dq) < 2.e-9 &&
          std::abs(gas[h] + E - gas0 - E0) < 1.e-14 &&
          std::abs(sx[h] - v0 + (q - q0)/c) < 1.e-14 &&
          std::abs(heat + 0.5*sx[h]*sx[h] - gas[h]) < 1.e-14)) {
        std::cerr << "Moving absorption retry E=" << E << " F/c=" << q
                  << " dE=" << dE << " dF/c=" << dq << '\n';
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
    const bool ok = check_equilibrium() && check_stiff_exchange() && check_deep_absorption() &&
        check_marshak_source() && check_source_jacobian(0.32, 0.125, 0.75, 0.35) &&
        check_source_jacobian(0.65, 0.1875, 0.36, 0.9) &&
        check_source_jacobian(0.99999, 0.165, 0.002, 0.01) &&
        check_mixed_frame({0.375, 0.25, -0.125}) && check_mixed_frame({1., 0., 0.}) &&
        check_momentum() && check_beam(1., 0., 0.) && check_beam(0.8, 0., 5.) &&
        check_beam(1., 0.5, 5., 0x1p25) && check_moving_absorber();
    physcon().kb = 1.380658e-16;
    physcon().mh = 1.6733e-24;
    grid::set_fgamma(5./3.);
    const bool cold = check_cold_absorption();
    hpx::finalize();
    return ok && cold ? 0 : 1;
}

int main(int argc, char** argv) {
    return hpx::init(argc, argv);
}

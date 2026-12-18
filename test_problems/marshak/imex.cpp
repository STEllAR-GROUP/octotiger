// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include <hpx/hpx_init.hpp>

#include "octotiger/grid.hpp"
#include "octotiger/options.hpp"
#include "octotiger/physcon.hpp"
#include "octotiger/radiation/opacities.hpp"
#include "octotiger/radiation/rad_grid.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

namespace {
// Single-step PD-ARS probes (He, Wibking & Krumholz 2024, equations 28–29,
// 57 and 62). The initial profile includes all ghosts. With INX >= 8, the
// central corrector stencil reads only interior predictor values.
constexpr int mid = RAD_BW + INX / 2;
constexpr int hmid = hindex(H_BW + INX / 2, H_BW + INX / 2, H_BW + INX / 2);
constexpr double courant = 0.2;

template<class Energy, class Flux>
void initialize(rad_grid& block, double dx, Energy energy, Flux flux, double fy = 0., double fz = 0.) {
    hydro::x_type x(NDIM);
    for (auto& axis : x) axis.reserve(H_N3);
    constexpr int hc = H_BW + INX / 2;
    for (int i = 0; i < H_NX; ++i)
        for (int j = 0; j < H_NX; ++j)
            for (int k = 0; k < H_NX; ++k) {
                x[0].push_back((i - hc) * dx);
                x[1].push_back((j - hc) * dx);
                x[2].push_back((k - hc) * dx);
            }
    for (int i = 0; i < RAD_NX; ++i) {
        const double e = energy(i - mid), f = flux(i - mid);
        for (int j = 0; j < RAD_NX; ++j)
            for (int k = 0; k < RAD_NX; ++k) {
                block.set_field(e, rad_grid::er_i, i, j, k);
                block.set_field(f, rad_grid::fx_i, i, j, k);
                block.set_field(fy, rad_grid::fy_i, i, j, k);
                block.set_field(fz, rad_grid::fz_i, i, j, k);
            }
    }
    block.set_X(x);
    block.store();
}

struct Material {
    hydro::state_type fields;
    std::vector<real> gas, tau, sx, sy, sz;

    template<class Gas>
    Material(rad_grid& block, Gas energy)
      : fields(spc_i + 1), sx(H_N3, 0.), sy(H_N3, 0.), sz(H_N3, 0.) {
        fields[spc_i].assign(H_N3, 1.);
        block.compute_mmw(fields);
        gas.reserve(H_N3);
        tau.reserve(H_N3);
        for (int i = 0; i < H_NX; ++i) {
            const double e = energy(i - H_BW - INX / 2);
            gas.insert(gas.end(), H_NX * H_NX, e);
            tau.insert(tau.end(), H_NX * H_NX, std::pow(e, 1. / grid::get_fgamma()));
        }
    }

    void stage(rad_grid& block, double dt, int rk, double chi, const real* depths = nullptr) {
        const double beta = rk == 0 ? 1. : 0.5;
        block.compute_flux(0., chi, depths, dt);
        block.advance(dt, beta);
        block.rad_imp(gas, tau, sx, sy, sz, fields[spc_i], beta * dt, rk == 0, rk != 0);
    }
};

enum class Transport { uniform, local, unattenuated };

// In Marshak units e_gas = E in LTE. Recover D from the change in their
// sum, since absorption redistributes energy between the two reservoirs.
// The perturbation is quadratic in cell index, so its curvature is known
// exactly even for cell averages. F = -D dE/dx is well prepared.
double diffusion(double depth, double slope, Transport mode = Transport::uniform) {
    constexpr double curvature = -0.002;
    const double dx = depth / MARSHAK_OPAC, c = physcon().c;
    const double dt = courant * dx / c;
    const double exact = c / (3. * MARSHAK_OPAC);
    const auto energy = [=](double x) { return 2. + x * (slope + 0.5 * curvature * x); };
    const auto flux = [=](double x) { return -exact * (slope + curvature * x) / dx; };
    rad_grid block(dx);
    initialize(block, dx, energy, flux);
    Material gas(block, energy);
    real* depths = nullptr;
    if (mode == Transport::local) {
        depths = block.begin_tau_exchange(false);
        std::fill_n(depths, RAD_N3, depth);
        block.end_tau_exchange();
    }
    for (int stage = 0; stage < 2; ++stage)
        gas.stage(block, dt, stage, mode == Transport::uniform ? MARSHAK_OPAC : 0., depths);
    const double delta = (block.get_field(rad_grid::er_i, mid, mid, mid) - energy(0.))
        + (gas.gas[hmid] - energy(0.));
    return delta * dx * dx / (dt * curvature * exact);
}

// From F=0 and a linear E profile the two PD-ARS stages both produce
// F = -D grad(E) z/(1+z) to leading order in F/(c E), z = c chi dt.
bool flux_relaxation(double depth) {
    constexpr double slope = 0.04;
    const double dx = depth / MARSHAK_OPAC, c = physcon().c;
    const double dt = courant * dx / c, z = courant * depth;
    const double expected = -c * slope / (3. * depth) * (z / (1. + z));
    const auto energy = [](double x) { return 2. + slope * x; };
    rad_grid block(dx);
    initialize(block, dx, energy, [](double) { return 0.; });
    Material gas(block, energy);
    for (int stage = 0; stage < 2; ++stage) {
        gas.stage(block, dt, stage, MARSHAK_OPAC);
        const double f = block.get_field(rad_grid::fx_i, mid, mid, mid);
        if (!(std::abs(f / expected - 1.) < 1.e-4)) {
            std::cerr << "Flux relaxation at depth " << depth << " stage " << stage
                      << " F=" << f << " expected " << expected << '\n';
            return false;
        }
    }
    return true;
}

bool thick_limit() {
    opts().problem = MARSHAK;
    physcon().c = 2.99792458e10;
    bool ok = true;
    for (double depth : {100., 1.e4, 1.e6}) {
        const double smooth = diffusion(depth, 0.04);
        const double peak = diffusion(depth, 0.);
        std::cout << "Cell optical depth " << depth << " D / (c / 3 chi) on slope "
                  << smooth << ", at extremum " << peak << '\n';
        // A slope of 0.001 puts the maximum halfway between two centers.
        // Both alignments should recover the same local diffusivity.
        const double between = diffusion(depth, 0.001);
        std::cout << "At a face-centered maximum " << between << '\n';
        ok &= std::abs(smooth - 1.) < 0.01 && std::abs(peak - 1.) < 0.01
            && std::abs(between - 1.) < 0.01;
        if (depth == 1.e4) {
            const double local = diffusion(depth, 0., Transport::local);
            if (!(std::abs(local - peak) < 1.e-8)) {
                std::cerr << "Local optical depths gave D ratio " << local << " instead of " << peak << '\n';
                ok = false;
            }
        }
        ok &= flux_relaxation(depth);
    }
    const double unattenuated = diffusion(1.e4, 0., Transport::unattenuated);
    std::cout << "Unattenuated extremum control at depth 10000, D / (c / 3 chi) "
              << unattenuated << '\n';
    return ok && std::isfinite(unattenuated) && unattenuated > 10.;
}

// For a right-going beam E_i = 2^i, van Leer gives E_{i+1/2} = 4 E_i/3.
// The semidiscrete eigenvalue is therefore -2/3 on a unit grid. Compare
// to that evolution to isolate the time error from spatial truncation.
double streaming_error(double dt) {
    const auto energy = [](int i) { return std::ldexp(1., i); };
    rad_grid block(1.);
    initialize(block, 1., energy, energy);
    for (double beta : {1., 0.5}) {
        block.compute_flux(0., 0., nullptr, dt);
        block.advance(dt, beta);
    }
    const double z = -dt * (2. / 3.);
    const double value = block.get_field(rad_grid::er_i, mid, mid, mid);
    if (std::abs(value - (1. + z + 0.5 * z * z)) > 1.e-13) return 0.;
    return std::abs(value - std::exp(z));
}

bool thin_limit() {
    physcon().c = 1.;
    const double coarse = streaming_error(3./64.), fine = streaming_error(3./128.);
    std::cout << "Vacuum exponential beam local errors " << coarse << ", " << fine << '\n';
    return std::abs(coarse / fine - 8.) < 0.05;
}

// The beam is exactly admissible at the fainter neighbor's energy.
// The donor bound leaves 0.22119 there, versus 0.21208 without it.
bool receding_beam() {
    physcon().c = 1.;
    for (int sign : {-1, 1}) {
        rad_grid block(1.);
        initialize(block, 1., [=](int x) { return sign*x < 0 ? 1. : 0.25; },
            [=](int x) { return sign*x < 0 ? -0.25 * sign : 0.; });
        block.compute_flux(0., 1.e6, nullptr, 1. / 3.);
        block.advance(1. / 3., 1.);
        const auto e = block.get_field(rad_grid::er_i, mid, mid, mid);
        if (!(e > 0.22 && e < 0.222)) {
            std::cerr << "Receding beam drained the adjacent cell\n";
            return false;
        }
    }
    return true;
}

// At a discontinuous, moving radiation front, using only the central
// pressure flux can transport momentum without enough radiation energy.
// Compare the shared interface against the thin HLL control.
bool moving_front() {
    physcon().c = 1.;
    const auto probe = [](double depth, double flux) {
        rad_grid block(1.);
        initialize(block, 1., [](int x) { return x < 0 ? 1. : 1.e-9; },
            [=](int x) { return x < 0 ? flux : 0.; });
        block.compute_flux(0., depth, nullptr, courant);
        block.advance(courant, 1.);
        return block.get_field(rad_grid::er_i, mid, mid, mid);
    };
    for (double flux : {0., -1.e-3}) {
        const double full = probe(0., flux), guarded = probe(1.e6, flux);
        if (full != guarded || !(full > 0.01)) {
            std::cerr << "Unresolved front HLL energy " << full << ", guarded " << guarded << '\n';
            return false;
        }
    }
    return true;
}

// Uniform moving LTE (He, Wibking & Krumholz 2024, section 5.5).
// Boost an isotropic radiation stress tensor with E'=1, P'=I/3 exactly.
// With no spatial gradients a stage must preserve this state through
// second order in beta, even for unequal energy and flux mean opacities.
bool boosted_equilibrium() {
    opts().problem = STAR;
    physcon().kb = 1.;
    // Binary fractions keep unit thermal energy exactly recoverable
    // from the total energy, with no need for a dual-energy fallback.
    constexpr double v[] = {0.25, -0.5, 1.};
    constexpr double v2 = v[0]*v[0] + v[1]*v[1] + v[2]*v[2];
    constexpr double gas0 = 1. + 0.5 * v2;
    bool ok = true;
    for (double T : {1., 0x1p24}) {
        // Unit density, mu and heat, gamma=3/2. Change the temperature
        // scale to move from absorption to scattering dominated opacity.
        physcon().mh = 2. * T;
        const double chi = kappa_R(1., 1., 1., 0., 0.);
        const double ratio = kappa_p(1., 1., 1., 0., 0.) / chi;
        if (!(T == 1. ? ratio > 3. : (ratio > 0. && ratio < 0.05))) return false;
        const double dx = 1.e5 / chi;
        for (double c : {128., 256.}) {
            physcon().c = c;
            physcon().sigma = c / (4. * T*T*T*T);
            const double beta2 = v2 / (c*c), gamma2 = 1. / (1. - beta2);
            const double e0 = gamma2 * (1. + beta2 / 3.);
            const auto f0 = [=](int d) { return (4. / 3.) * gamma2 * v[d]; };
            rad_grid block(dx);
            initialize(block, dx, [=](int) { return e0; }, [&](int) { return f0(0); }, f0(1), f0(2));
            Material gas(block, [](int) { return 1.; });
            std::fill(gas.gas.begin(), gas.gas.end(), gas0);
            std::vector<real>* momentum[] = {&gas.sx, &gas.sy, &gas.sz};
            for (int d = 0; d < NDIM; ++d)
                std::fill(momentum[d]->begin(), momentum[d]->end(), v[d]);
            for (int stage = 0; stage < 2; ++stage) {
                gas.stage(block, courant * dx / c, stage, chi);
                // Only the gas predictor is averaged with its initial state.
                const double w = stage == 0 ? 0.5 : 1.;
                const double e = block.get_field(rad_grid::er_i, mid, mid, mid);
                const double heat = std::pow(gas.tau[hmid], grid::get_fgamma());
                double kinetic = 0., flux_error2 = 0., impulse_error2 = 0.;
                for (int d = 0; d < NDIM; ++d) {
                    const double f = block.get_field(rad_grid::fx_i + d, mid, mid, mid);
                    const double p = (*momentum[d])[hmid];
                    const double df = (f / e - f0(d) / e0) / c;
                    const double dp = (p - v[d]) + w * (f - f0(d)) / (c*c);
                    kinetic += 0.5 * p * p;
                    flux_error2 += df * df;
                    impulse_error2 += dp * dp;
                }
                const double balance = (gas.gas[hmid] - gas0) + w * (e - e0);
                std::cout << "Boosted LTE chi_P/chi_R=" << ratio << " beta=" << std::sqrt(beta2)
                          << " stage " << stage << " dE=" << e - e0 << " dheat=" << heat - 1.
                          << " df=" << std::sqrt(flux_error2) << " energy error=" << balance
                          << " impulse error=" << std::sqrt(impulse_error2) << '\n';
                // The first neglected terms are even in energy and odd in flux.
                ok &= std::abs(e - e0) < 32. * beta2 * beta2 && std::abs(heat - 1.) < 32. * beta2 * beta2
                    && std::sqrt(flux_error2) < 8. * beta2 * std::sqrt(beta2)
                    && std::abs(balance) < 1.e-14 && std::sqrt(impulse_error2) < 1.e-14
                    && std::abs(heat + kinetic - gas.gas[hmid]) < 1.e-14;
            }
        }
    }
    return ok;
}

// In thermal equilibrium the incident flux, e.g. after a pressure
// gradient, may exceed c E chi_R/chi_P. Both stages must still damp
// with chi_R. For uniform flux, (F0 + F1)/(2 + z) = F1 = F0/(1 + z).
bool equilibrium_drag() {
    opts().problem = STAR;
    opts().Z[0] = 1.;
    const double c = physcon().c = 0x1p16;
    physcon().kb = 1.;
    physcon().mh = 2.;
    physcon().sigma = 0.25; // T = 1, E = 1/c, E/(rho c^2) = 2^-48
    const double chi = kappa_R(1., 1., 1., 0., 1.);
    constexpr double z = 1.e5;
    const double dx = z / (courant * chi);
    bool ok = kappa_p(1., 1., 1., 0., 1.) > 30. * chi;
    for (double f0 : {0.01, 0.1}) {
        rad_grid block(dx);
        initialize(block, dx, [=](int) { return 1. / c; }, [=](int) { return f0; });
        Material gas(block, [](int) { return 1.; });
        for (int stage = 0; stage < 2; ++stage) {
            gas.stage(block, courant * dx / c, stage, chi);
            const double e = block.get_field(rad_grid::er_i, mid, mid, mid);
            const double f = block.get_field(rad_grid::fx_i, mid, mid, mid);
            const double w = stage == 0 ? 0.5 : 1.;
            const double ratio = f * (1. + z) / f0;
            std::cout << "Equilibrium f_in=" << f0 << " stage " << stage
                      << " F / Rosseland prediction " << ratio << '\n';
            ok &= std::abs(ratio - 1.) < 2.e-9 && std::abs(c * e - 1.) < 2.e-9
                && std::abs(gas.gas[hmid] - 1. + w * (e - 1./c)) < 1.e-14
                && std::abs(gas.sx[hmid] * (c*c) + w * (f - f0)) < 1.e-14;
        }
    }
    opts().Z[0] = 0.;
    return ok;
}

// In moving LTE gas, use perpendicular flow and energy gradient to
// resolve advection and diffusion separately, even at beta*tau >> 1.
// Unit density, T = e_gas and E_LTE = T^4 in these units.
bool moving_diffusion() {
    opts().problem = STAR;
    const double c = physcon().c = 1.e6;
    physcon().kb = 1.;
    physcon().mh = 2.;
    physcon().sigma = c / 4.;
    constexpr double beta = 1.e-3, slope = 0.01;
    const double v = beta * c;
    const auto energy = [](double x) { return 1. + slope * x; };
    const auto heat = [=](double x) { return std::sqrt(std::sqrt(energy(x))); };
    const double chi = kappa_R(1., 1., 1., 0., 0.);
    const double ratio = kappa_p(1., 1., 1., 0., 0.) / chi;
    std::cout << "Moving LTE at v/c=" << beta << ", chi_P/chi_R=" << ratio << '\n';
    bool ok = ratio > 3.;
    for (double depth : {1.e4, 1.e5, 1.e6}) {
        const double dx = depth / chi, dt = courant * dx / c;
        rad_grid block(dx);
        initialize(block, dx, energy, [](double) { return 0.; });
        Material gas(block, heat);
        std::fill(gas.sy.begin(), gas.sy.end(), v);
        for (auto& e : gas.gas) e += 0.5 * v * v;
        auto* depths = block.begin_tau_exchange(false);
        for (int i = 0; i < RAD_NX; ++i)
            std::fill_n(depths + rindex(i, 0, 0), RAD_NX * RAD_NX,
                        dx * kappa_R(1., heat(i - mid), 1., 0., 0.));
        block.end_tau_exchange();
        for (int stage = 0; stage < 2; ++stage) {
            gas.stage(block, dt, stage, 0., depths);
            const double e = block.get_field(rad_grid::er_i, mid, mid, mid);
            const double fx = block.get_field(rad_grid::fx_i, mid, mid, mid);
            const double fy = block.get_field(rad_grid::fy_i, mid, mid, mid);
            const double diff = fx / (-c * slope / (3. * depth));
            const double adv = fy / ((4. / 3.) * e * gas.sy[hmid]);
            // The initial zero flux needs one finite implicit relaxation.
            const double tol = 1. / (courant * depth) + 10. * beta * beta;
            std::cout << "Depth " << depth << " stage " << stage << " diffusion ratio " << diff
                      << ", advection ratio " << adv << ", dE " << e - 1. << '\n';
            ok &= std::abs(diff - 1.) < tol && std::abs(adv - 1.) < tol
                && std::abs(e - 1.) < 5. * beta * beta && gas.sx[hmid] < 0. && gas.sy[hmid] < v;
        }
    }
    return ok;
}

// In a uniform Marshak cell d(E-e)/dt = -2 c chi (E-e). The two
// implicit stages combine to backward Euler for this linear source.
bool source_relaxation() {
    opts().problem = MARSHAK;
    physcon().c = 1.;
    const auto error = [](double z) {
        rad_grid block(1.);
        initialize(block, 1., [](double) { return 2.; }, [](double) { return 0.; });
        Material gas(block, [](double) { return 1.; });
        for (int stage = 0; stage < 2; ++stage)
            gas.stage(block, z / (2. * MARSHAK_OPAC), stage, MARSHAK_OPAC);
        const double difference = block.get_field(rad_grid::er_i, mid, mid, mid) - gas.gas[hmid];
        if (!(std::abs(difference - 1. / (1. + z)) < 1.e-8)) return -1.;
        return std::abs(difference - std::exp(-z));
    };
    const double coarse = error(0.02), fine = error(0.01);
    std::cout << "Source-only backward Euler local errors " << coarse << ", " << fine << '\n';
    return coarse > 0. && fine > 0. && std::abs(coarse / fine - 4.) < 0.1;
}

// The gas travels at 2 relative to the inertial frame and 2.5 relative
// to the rotating grid. The gas sound speed is 1.5 for gamma = 3/2.
bool acoustic_limit() {
    opts().problem = SUBCRITICAL_SHOCK;
    hydro::state_type gas(spc_i + 1);
    hydro::x_type pos(NDIM);
    for (auto& axis : pos) axis.assign(H_N3, 0.);
    pos[1].assign(H_N3, 1.);
    rad_grid block(1.);
    constexpr int low = RAD_BW;
    for (int i = low; i < low + INX; ++i)
        for (int j = low; j < low + INX; ++j)
            for (int k = low; k < low + INX; ++k)
                block.set_field(9., rad_grid::er_i, i, j, k);
    for (double density : {1.e-12, 1., 1.e3}) {
        gas[rho_i].assign(H_N3, density);
        gas[spc_i].assign(H_N3, density);
        gas[sx_i].assign(H_N3, 2. * density);
        gas[sy_i].assign(H_N3, 0.);
        gas[sz_i].assign(H_N3, 0.);
        gas[egas_i].assign(H_N3, 5. * density);
        gas[tau_i].assign(H_N3, std::pow(3. * density, 2. / 3.));
        timestep_t step{};
        step.a = 4.;
        const double dx = density == 1.e3 ? 1.e15 : 1.;
        block.limit_hydro_timestep(step, gas, pos, dx, .5);
        // A linear-in-depth weight would give a finite pressure even
        // as the density vanishes. Fully trapped radiation adds 4/rho.
        const double trapped = density < 1. ? 0. :
            density > 1. ? 1. : std::exp(-2. / (3. * shock_opacity));
        const double expected = 2.5 + std::sqrt(2.25 + 4. * trapped / density);
        if (!(std::abs(step.a - expected) <= 1.e-13)) {
            std::cerr << "Acoustic speed at density " << density << " was " << step.a
                      << ", expected " << expected << '\n';
            return false;
        }
        step.a = 10.;
        block.limit_hydro_timestep(step, gas, pos, dx, .5);
        if (step.a != 10.) return false;
    }
    // Test a stationary, cold cell without a gas face winner.
    gas[rho_i].assign(H_N3, 1.);
    gas[spc_i].assign(H_N3, 1.);
    gas[sx_i].assign(H_N3, 0.);
    gas[egas_i].assign(H_N3, 0.);
    gas[tau_i].assign(H_N3, 0.);
    timestep_t cold{};
    block.limit_hydro_timestep(cold, gas, pos, 1.e17, 0.);
    if (!(std::abs(cold.a - 2.) <= 1.e-13 && cold.ul.size() > sz_i &&
          cold.ul == cold.ur && cold.ul[rho_i] == 1. && cold.ul[sz_i] == 0.)) return false;
    // Direct heat 0.04 is above the hydro switch and below the source
    // switch. The hydro sound speed uses 0.04 even if the tracer gives 3.
    gas[sz_i].assign(H_N3, 2.);
    gas[egas_i].assign(H_N3, 2.04);
    gas[tau_i].assign(H_N3, std::pow(3., 2. / 3.));
    timestep_t warm{};
    block.limit_hydro_timestep(warm, gas, pos, 1.e17, .5);
    return std::abs(warm.a - (2. + std::sqrt(4.03))) <= 1.e-13 && warm.dim == 2 &&
        warm.ul[sz_i] == 2. && warm.ur == warm.ul;
}

bool exchange() {
    opts().problem = STAR;
    const double c = physcon().c = 2.;
    physcon().kb = 1.;
    physcon().mh = 2.;
    physcon().sigma = 0.125;
    const double dt = 1. / (c * kappa_R(1., 1., 1., 0., 0.));
    constexpr double e0 = 0.25, f0 = 0.125;
    rad_grid block(1.);
    initialize(block, 1., [](double) { return e0; }, [](double) { return f0; });
    Material gas(block, [](double) { return 1.; });
    for (int stage = 0; stage < 2; ++stage) {
        gas.stage(block, dt, stage, 0.);
        const double e = block.get_field(rad_grid::er_i, mid, mid, mid);
        const double f = block.get_field(rad_grid::fx_i, mid, mid, mid);
        // The predictor applies half the impulse to gas. The second
        // transport stage averages the radiation state with its start.
        const double weight = stage == 0 ? 0.5 : 1.;
        const double kinetic = 0.5 * gas.sx[hmid] * gas.sx[hmid]; // unit density
        const double heat = std::pow(gas.tau[hmid], grid::get_fgamma());
        if (!(gas.sx[hmid] > 0 && std::abs(e - e0) > 1.e-4 &&
              std::abs(heat + kinetic - gas.gas[hmid]) < 1.e-14 &&
              std::abs(gas.gas[hmid] - 1. + weight * (e - e0)) < 1.e-14 &&
              std::abs(gas.sx[hmid] + weight * (f - f0) / (c * c)) < 1.e-14)) {
            std::cerr << "Nonconservative energy or impulse at stage " << stage << '\n';
            return false;
        }
    }
    return true;
}
}

int hpx_main(int argc, char** argv) {
    if (argc == 2) opts().rad_kernel = argv[1];
    // Exercise the handoff from consumed face fluxes to CUDA source inputs.
    if (opts().rad_kernel == "cuda") opts().max_kernels_fused = 8;
    opts().radiation = opts().rad_implicit = true;
    opts().eos = IDEAL;
    opts().clight_retard = 1.;
    opts().code_to_g = opts().code_to_cm = opts().code_to_s = 1.;
    opts().n_species = 1;
    opts().n_fields = spc_i + 1;
    opts().atomic_mass = {2.};
    opts().atomic_number = {1.};
    opts().X = opts().Z = {0.};
    opts().dual_energy_sw1 = 0.001;
    opts().dual_energy_sw2 = 0.1;
    grid::set_fgamma(1.5);
    const bool thick = thick_limit(), thin = thin_limit(), positive = receding_beam() && moving_front(), conserved = exchange();
    const bool boosted = boosted_equilibrium(), drag = equilibrium_drag(), moving = moving_diffusion(), relaxation = source_relaxation();
    const bool acoustic = acoustic_limit();
    hpx::finalize();
    return acoustic && thick && thin && positive && conserved && boosted && drag && moving && relaxation ? 0 : 1;
}

int main(int argc, char** argv) {
    return hpx::init(argc, argv);
}

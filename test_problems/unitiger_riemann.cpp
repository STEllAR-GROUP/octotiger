// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/unitiger/unitiger.hpp"
#include "octotiger/unitiger/hydro.hpp"
#include "octotiger/unitiger/physics.hpp"
#include "octotiger/unitiger/physics_impl.hpp"
#include "octotiger/unitiger/riemann.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using phys = physics<3>;
using method = unitiger_riemann::method;
using state = std::vector<double>;
using vec = std::array<double, 3>;
constexpr double gamma_gas = 1.4;
constexpr vec x{0.125, -0.25, 0.5};

void near(const char* label, double value, double expected) {
    if (!(std::abs(value - expected) <= 2e-12 * std::max(1.0, std::abs(expected)))) {
        std::fprintf(stderr, "%s: got %.17g, expected %.17g\n", label, value, expected);
        throw std::runtime_error("Unitiger face flux mismatch");
    }
}

state make_state(double rho, double p, const vec& v, double entropy, double phi) {
    const double kinetic = 0.5*rho*(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
    return {rho, p/(phys::fgamma_-1) + kinetic, rho*entropy, rho*phi,
        rho*v[0], rho*v[1], rho*v[2], 0.25*rho, -0.5*rho, 0.75*rho,
        rho/2, rho/4, rho/8, rho/16, rho/16};
}

// The physical ALE flux for one uniform primitive state is independent of
// both the HLLC star-state construction and the numerical fallback logic.
state physical_flux(const state& u, double p, int dim, double face_speed) {
    const double v = u[phys::sx_i+dim]/u[phys::rho_i];
    state f = u;
    for (double& field : f) field *= v - face_speed;
    f[phys::sx_i+dim] += p;
    f[phys::egas_i] += p*v + f[phys::pot_i];
    for (int axis = 0; axis < 3; ++axis) {
        const int j = (axis+1)%3, k = (axis+2)%3;
        if (dim == k) f[phys::lx_i+axis] += x[j]*p;
        if (dim == j) f[phys::lx_i+axis] -= x[k]*p;
    }
    return f;
}

state solve(const state& ul, double pl, const state& ur, double pr, int dim,
            double face_speed, method expected_method) {
    auto f = ul;
    double sl, sr;
    const auto used = unitiger_riemann::face_flux<3, phys>(ul, ur, dim, x, face_speed, f, sl, sr);
    if (used != expected_method) throw std::runtime_error("Unexpected Riemann solver branch");
    const double cl = std::sqrt(phys::fgamma_*(pl/ul[0]));
    const double cr = std::sqrt(phys::fgamma_*(pr/ur[0]));
    const double vl = ul[phys::sx_i+dim]/ul[0] - face_speed;
    const double vr = ur[phys::sx_i+dim]/ur[0] - face_speed;
    near("left full Davis speed", sl, std::min(vl-cl, vr-cr));
    near("right full Davis speed", sr, std::max(vl+cl, vr+cr));
    const auto& donor = f[0] >= 0 ? ul : ur;
    near("entropy flux", f[phys::tau_i], f[0]*donor[phys::tau_i]/donor[0]);
    near("potential energy flux", f[phys::pot_i], f[0]*donor[phys::pot_i]/donor[0]);
    return f;
}

void check_contacts_and_supersonic_fluxes() {
    constexpr double face_speed = -0.25;
    for (int dim = 0; dim < 3; ++dim) {
        for (double relative : {0.0, -0.375, 0.375, -4.0, 4.0}) {
            vec vl{0.25, -0.5, 0.75}, vr{-0.25, 0.125, -0.375};
            vl[dim] = vr[dim] = face_speed + relative;
            // The supersonic cases have jumps in normal velocity and pressure as well.
            const double pl = 0.5, pr = std::abs(relative) > 1.0 ? 0.9 : pl;
            if (std::abs(relative) > 1.0) vr[dim] += 0.5;
            const auto ul = make_state(2.0, pl, vl, 0.5, -2.0);
            const auto ur = make_state(0.5, pr, vr, 1.5, 3.0);
            const auto f = solve(ul, pl, ur, pr, dim, face_speed, method::hllc);
            const auto expected = relative >= 0 ? physical_flux(ul, pl, dim, face_speed)
                                                : physical_flux(ur, pr, dim, face_speed);
            for (std::size_t i = 0; i < f.size(); ++i) near("upwind face flux", f[i], expected[i]);
        }
    }
}

void check_sod() {
    const auto ul = make_state(1.0, 1.0, {}, 0.25, -1.25);
    const auto ur = make_state(0.125, 0.1, {}, 1.75, 0.5);
    const auto f = solve(ul, 1.0, ur, 0.1, 0, 0.0, method::hllc);
    // Full Davis bounds are +/-sqrt(1.4); the left star has rho=7/11, p=1/5.
    near("Sod mass flux", f[0], 0.43026034786179024);
    near("Sod momentum flux", f[phys::sx_i], 0.49090909090909085);
    near("Sod total energy flux", f[phys::egas_i], 1.1617029392268334 - 1.25*f[0]);
}

void check_hll_fallback() {
    // Strong expansion makes the HLLC star pressure negative. HLL still
    // has a physical intermediate state. It transports tracers by mass flux.
    const double pl = 0.4, pr = 0.32;
    const auto ul = make_state(1.0, pl, {-1.5, 0.25, -0.5}, 1.0, -2.0);
    const auto ur = make_state(0.4, pr, {1.25, -0.125, 0.375}, 2.0, 1.5);
    const double sl = -1.5-std::sqrt(gamma_gas*pl), sr = 1.25+std::sqrt(gamma_gas*pr/0.4);
    const auto f = solve(ul, pl, ur, pr, 0, 0.0, method::hll);
    auto fl = physical_flux(ul, pl, 0, 0.0), fr = physical_flux(ur, pr, 0, 0.0);
    fl[phys::egas_i] -= fl[phys::pot_i];
    fr[phys::egas_i] -= fr[phys::pot_i];
    for (int i : {phys::rho_i, phys::egas_i, phys::sx_i, phys::sy_i, phys::sz_i}) {
        const double hll = (sr*fl[i] - sl*fr[i] + sl*sr*(ur[i]-ul[i]))/(sr-sl);
        near("HLL flux", f[i], i == phys::egas_i ? hll + f[phys::pot_i] : hll);
    }
}

void check_unselected_star() {
    // MathLib's Full Davis shear regression. All input components are finite.
    // The contact lies at the face and selects the left star, but the right
    // star-energy numerator 64*rho overflows. The HLL middle is admissible.
    phys::set_fgamma(2.0);
    const double rho = std::ldexp(1.0, std::numeric_limits<double>::max_exponent-6);
    const double p = 8*rho;
    const auto ul = make_state(rho, p, {0, 0, 0}, 1, 0);
    const auto ur = make_state(rho, p, {0, 4, 0}, 1, 0);
    const auto f = solve(ul, p, ur, p, 0, 0.0, method::hll);
    near("unselected star HLL mass flux", f[phys::rho_i], 0);
    near("unselected star HLL pressure", f[phys::sx_i]/rho, 8);
    near("unselected star HLL shear flux", f[phys::sy_i]/rho, -8);
    near("unselected star HLL energy flux", f[phys::egas_i]/rho, -16);
    phys::set_fgamma(gamma_gas);
}

void check_exact_fallback() {
    // The entropy tracer supplies the thermal energy in these cold streams.
    // HLLC predicts negative star pressure and HLL predicts negative middle
    // energy. The ideal-gas exact solution is two symmetric rarefactions.
    const double p = gamma_gas-1;
    auto ul = make_state(1.0, p, {-1.0, 0.0, 0.0}, 1.0, -2.0);
    auto ur = make_state(1.0, p, { 1.0, 0.0, 0.0}, 1.0,  3.0);
    ul[phys::egas_i] = ur[phys::egas_i] = 0.5;
    const double c = std::sqrt(gamma_gas*p);
    const double pstar = p*std::pow(1 - (gamma_gas-1)/(2*c), 2*gamma_gas/(gamma_gas-1));
    const double rhostar = std::pow(pstar/p, 1/gamma_gas);
    for (double face_speed : {-0.0625, 0.0, 0.0625}) {
        const auto f = solve(ul, p, ur, p, 0, face_speed, method::exact);
        const double mass = -face_speed*rhostar;
        const double phi = mass >= 0 ? -2.0 : 3.0;
        near("two-rarefaction mass flux", f[0], mass);
        near("two-rarefaction momentum flux", f[phys::sx_i], pstar);
        near("two-rarefaction energy flux", f[phys::egas_i], -face_speed*pstar/(gamma_gas-1) + mass*phi);
    }
}

void check_collapsed_wave_speeds() {
    // The entropy tracer resolves the cold gas pressure even though adding
    // the sound speed to the normal velocity rounds to the velocity itself.
    const double p = 1e-40;
    const auto u = make_state(1.0, p, {1, 0, 0}, std::pow(p/(gamma_gas-1), 1/gamma_gas), -0.25);
    const auto f = solve(u, p, u, p, 0, 0.0, method::exact);
    const auto expected = physical_flux(u, p, 0, 0.0);
    for (std::size_t i = 0; i < f.size(); ++i) near("cold gas flux", f[i], expected[i]);
}

void check_exact_shock_and_vacuum() {
    // Standard Sod solution sampled in the left star behind the rarefaction.
    const auto sod = unitiger_riemann::sample_exact(1.0, 0.0, 1.0, 0.125, 0.0, 0.1, gamma_gas);
    near("exact Sod density", sod.rho, 0.4263194281784952);
    near("exact Sod velocity", sod.velocity, 0.9274526200489500);
    near("exact Sod pressure", sod.pressure, 0.3031301780506469);
    const auto vacuum = unitiger_riemann::sample_exact(1.0, -6.0, 1.0, 1.0, 6.0, 1.0, gamma_gas);
    near("central vacuum density", vacuum.rho, 0.0);
    near("central vacuum pressure", vacuum.pressure, 0.0);
}

} // namespace

int main() {
    check_contacts_and_supersonic_fluxes();
    check_sod();
    check_hll_fallback();
    check_unselected_star();
    check_exact_fallback();
    check_collapsed_wave_speeds();
    check_exact_shock_and_vacuum();
}

// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/unitiger/sod_reference.hpp"
#include "octotiger/unitiger/nonideal_sod_reference.hpp"

#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace {

void near(const char* name, double value, double expected, double tolerance=2e-12) {
    if (!(std::abs(value - expected) < tolerance)) {
        std::fprintf(stderr, "%s: got %.17g, expected %.17g\n", name, value, expected);
        throw std::runtime_error("Planar hydro reference check failed");
    }
}

template<class State>
void check_state(const State& s, double density, double momentum, double energy) {
    near("density", s.density, density);
    near("momentum", s.momentum, momentum);
    near("energy", s.energy, energy);
}

void check_waves() {
    const auto& waves = unitiger_sod::wave_speeds();
    near("rarefaction head", waves.head, -1.1832159566199232);
    near("rarefaction tail", waves.tail, -0.07027281256118327);
    near("contact", waves.contact, 0.92745262004894995);
    near("shock", waves.shock, 1.7521557320301782);

    // Sample all five regions at multiple times along the same x/t rays.
    for (double t : {0.08, 0.2, 1.0}) {
        check_state(unitiger_sod::point_state(-1.5*t, t), 1.0, 0.0, 2.5);
        check_state(unitiger_sod::point_state(-0.5*t, t), 0.60293769649818088,
            0.34328054591268131, 1.3289024399516989);
        check_state(unitiger_sod::point_state(0.0, t), 0.42631942817849519,
            0.39539107064191551, 0.94117868733201906);
        check_state(unitiger_sod::point_state(1.4*t, t), 0.26557371170530706,
            0.24630703473721152, 0.87204449747837434);
        check_state(unitiger_sod::point_state(2.0*t, t), 0.125, 0.0, 0.25);
    }
}

void check_cell_averages() {
    // At t=0 this cell is 30 percent left state and 70 percent right.
    check_state(unitiger_sod::cell_average(-0.03, 0.07, 0.0), 0.3875, 0.0, 0.925);

    // Each interval crosses one distinct wave. Expected conserved averages
    // were computed from an independent 60-digit pressure bisection and
    // four-point Gauss integration on the smooth pieces (degree at most 7).
    constexpr double t = 0.2;
    check_state(unitiger_sod::cell_average(-0.28, -0.18, t), 0.94642400793979145,
        0.058469294019787144, 2.3218107045669715);
    check_state(unitiger_sod::cell_average(-0.07, 0.055, t), 0.45004732401434978,
        0.39144273928752964, 0.99033532618803503);
    check_state(unitiger_sod::cell_average(0.16, 0.21, t), 0.34752356260992099,
        0.32231163867131652, 0.90728983200560854);
    check_state(unitiger_sod::cell_average(0.32, 0.38, t), 0.19629698669573407,
        0.12492342391540980, 0.56549211956388787);
}

void check_integrals() {
    // Before either wave reaches the outflow boundary, only the pressure
    // flux difference, p_L - p_R = 0.9, changes the integral of momentum.
    constexpr int cells = 63;
    const double dx = 5.0/cells;
    for (double t : {0.0, 0.2, 1.0}) {
        double mass = 0, momentum = 0, energy = 0;
        for (int i = 0; i < cells; ++i) {
            const auto u = unitiger_sod::cell_average(-2.5+i*dx, -2.5+(i+1)*dx, t);
            mass += dx*u.density;
            momentum += dx*u.momentum;
            energy += dx*u.energy;
        }
        near("integrated mass", mass, 5*0.5625);
        near("integrated momentum", momentum, 0.9*t);
        near("integrated energy", energy, 5*1.375);
    }
}

void check_contacts() {
    using unitiger_contact::discontinuity_average;
    using unitiger_contact::wave_average;
    // Velocity and pressure are uniform. Every conserved cell average is
    // fixed by the mean density, including a cell that straddles the jump.
    const auto check_contact=[](const auto& u, double rho) {
        check_state(u,rho,0.5*rho,2.5+0.125*rho);
    };
    for (double time : {0.0,0.2,1.0}) {
        const double shift=0.5*time;
        check_contact(discontinuity_average(shift-0.2,shift,time),1.0);
        check_contact(discontinuity_average(shift,shift+0.2,time),0.5);
        check_contact(discontinuity_average(shift-0.025,shift+0.075,time),0.625);
    }
    const double pi=std::acos(-1.0);
    for (double time : {0.0,0.2,1.0,2.5}) {
        const double shift=0.5*time;
        // The average of the positive half-cycle of a sine is 2/pi.
        // Moving that interval an extra period checks wraparound as well.
        check_contact(wave_average(shift-1.0,shift-0.5,time),1.0+0.2/pi);
        check_contact(wave_average(shift-0.5,shift,time),1.0-0.2/pi);
        check_contact(wave_average(0.17,1.17,time),1.0);
    }
}

struct gas {
    static inline double A_=0., IPR_RC_=0.;
    static constexpr double B_=1., fgamma_=1.4, IPR_NR_tol=1.e-14;
    static constexpr int IPR_NR_maxiter=50;
};

void check_general_references() {
    using namespace unitiger_sod;
    // Compare the self-similar FV integral with an independent high-precision
    // ideal solution, including cells crossing each of the four wave edges.
    nonideal_sod_reference<gas> ideal(0.);
    for (int i=0; i<63; ++i) {
        const double a=-2.5+5.*i/63., b=a+5./63.;
        const auto expected=cell_average(a,b,1.);
        const auto value=ideal.average(a,b,1.);
        // Edge roots are solved to 44 mantissa bits, then their conservative
        // antiderivatives are differenced across a cell of width 5/63.
        near("FV self-similar mass",value.density,expected.density,4.e-11);
        near("FV self-similar momentum",value.momentum,expected.momentum,4.e-11);
        near("FV self-similar energy",value.energy,expected.energy,4.e-11);
    }
    for (bool ipr : {false,true}) {
        gas::A_=ipr ? 0. : 0.25;
        gas::IPR_RC_=ipr ? 0.5 : 0.;
        const double q=ipr ? 0.6 : 0.;
        nonideal_sod_reference<gas> shock(q);
        const auto L=material_state<gas>(1.,0.,1.,q), R=material_state<gas>(0.125,0.,0.1,q);
        double mass=0.,momentum=0.,energy=0.;
        constexpr double dx=5./128.;
        for (int i=0; i<128; ++i) {
            const double a=-2.5+i*dx;
            const auto v=shock.average(a,a+dx,1.);
            mass+=dx*v.density; momentum+=dx*v.momentum; energy+=dx*v.energy;
        }
        near("Sod mass integral",mass,2.5*(L.density+R.density));
        near("Sod momentum integral",momentum,0.9);
        near("Sod energy integral",energy,2.5*(L.energy+R.energy));
        nonideal_contact_reference<gas> contact(q);
        const auto l=material_state<gas>(1.,0.5,1.,q),r=material_state<gas>(0.5,0.5,1.,q);
        const auto mid=mixed_mean(0.25,l,r);
        check_state(contact.jump(-0.01,0.03,0.),mid.density,mid.momentum,mid.energy);
        const auto split=mixed_mean(0.5,contact.wave(-0.06,-0.03,0.2),contact.wave(-0.03,0.,0.2));
        const auto whole=contact.wave(-0.06,0.,0.2);
        check_state(whole,split.density,split.momentum,split.energy);
    }
}

} // namespace

int main() {
    check_waves();
    check_cell_averages();
    check_integrals();
    check_contacts();
    check_general_references();
}

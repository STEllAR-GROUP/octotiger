// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/unitiger/unitiger.hpp"
#include "octotiger/unitiger/hydro.hpp"
#include "octotiger/unitiger/physics.hpp"
#include "octotiger/unitiger/physics_impl.hpp"
#include "octotiger/unitiger/riemann_flux.hpp"
#include "octotiger/unitiger/riemann_hllc_simd.hpp"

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
using energy_flux = unitiger_riemann::energy_flux;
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
state physical_flux(const state& u, double p, int dim, double face_speed, const vec& point=x,
        energy_flux energy=energy_flux::gas_plus_potential) {
    const double v = u[phys::sx_i+dim]/u[phys::rho_i];
    state f = u;
    for (double& field : f) field *= v - face_speed;
    f[phys::sx_i+dim] += p;
    f[phys::egas_i] += p*v;
    if (energy == energy_flux::gas_plus_potential) f[phys::egas_i] += f[phys::pot_i];
    for (int axis = 0; axis < 3; ++axis) {
        const int j = (axis+1)%3, k = (axis+2)%3;
        if (dim == k) f[phys::lx_i+axis] += point[j]*p;
        if (dim == j) f[phys::lx_i+axis] -= point[k]*p;
    }
    return f;
}

template<method preferred = method::hllc>
state solve(const state& ul, double pl, const state& ur, double pr, int dim,
            double face_speed, method expected_method) {
    auto f = ul;
    double sl, sr;
    const auto used = unitiger_riemann::face_flux<3, phys, state, preferred>(ul, ur, dim, x, face_speed, f, sl, sr);
    if (used != expected_method) throw std::runtime_error("Unexpected Riemann solver branch");
    const double cl = std::sqrt(phys::fgamma_*(pl/ul[0]));
    const double cr = std::sqrt(phys::fgamma_*(pr/ur[0]));
    const double vl = ul[phys::sx_i+dim]/ul[0] - face_speed;
    const double vr = ur[phys::sx_i+dim]/ur[0] - face_speed;
    near("left full Davis speed", sl, std::min(vl-cl, vr-cr));
    near("right full Davis speed", sr, std::max(vl+cl, vr+cr));
    const auto& donor = f[0] >= 0 ? ul : ur;
    near("entropy flux", f[phys::tau_i], f[0]*donor[phys::tau_i]/donor[0]);
    near("potential energy flux", f[phys::pot_i], f[0]*0.5*(ul[phys::pot_i]/ul[0]+ur[phys::pot_i]/ur[0]));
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
            auto expected = relative >= 0 ? physical_flux(ul, pl, dim, face_speed)
                                                : physical_flux(ur, pr, dim, face_speed);
            expected[phys::egas_i] -= expected[phys::pot_i];
            expected[phys::pot_i] = expected[0]*0.5*(-2.0+3.0);
            expected[phys::egas_i] += expected[phys::pot_i];
            for (std::size_t i = 0; i < f.size(); ++i) near("upwind face flux", f[i], expected[i]);
            const auto hll = solve<method::hll>(ul, pl, ur, pr, dim, face_speed, method::hll);
            if (relative == 0.0) {
                const double c = std::sqrt(gamma_gas*pr/ur[phys::rho_i]);
                near("HLL transverse density damping", hll[phys::rho_i], c*(ul[phys::rho_i]-ur[phys::rho_i])/2);
            } else if (std::abs(relative) > 1.0) {
                for (std::size_t i = 0; i < hll.size(); ++i) near("supersonic HLL flux", hll[i], expected[i]);
            }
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
    near("Sod total energy flux", f[phys::egas_i], 1.1617029392268334 + 0.5*(-1.25+0.5)*f[0]);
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

struct face_case {
    state left, right;
    method expected;
};

void compare_four_lanes(const std::array<face_case,4>& face, int dim);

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
    const auto regular=make_state(1.0, 1.0, {}, 1.0, 0.25);
    const face_case fast{regular,regular,method::hllc};
    compare_four_lanes({fast,fast,face_case{ul,ur,method::hll},fast}, 0);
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
        constexpr double phi = 0.5*(-2.0+3.0);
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
    const auto regular=make_state(1.0, 1.0, {}, 1.0, 0.25);
    const face_case fast{regular,regular,method::hllc};
    compare_four_lanes({fast,fast,fast,face_case{u,u,method::exact}}, 0);
}

template<int Lanes, method preferred = method::hllc>
void compare_lanes(const std::array<face_case,Lanes>& face, int dim, energy_flux energy) {
    static_assert(Lanes==4 || Lanes==8);
    constexpr int fields = phys::spc_i+5;
    // Extra padding separates faces, just as distinct rolling face slots can
    // lie anywhere in memory. Each face has a different physical center.
    std::array<std::array<double,4*fields+1>,Lanes/4> left, right, flux;
    std::array<double,Lanes> face_speed, max_speed;
    std::array<std::array<double,Lanes>,3> points;
#ifndef NDEBUG
    for (auto& values : flux) values.fill(std::numeric_limits<double>::signaling_NaN());
    max_speed.fill(std::numeric_limits<double>::signaling_NaN());
#endif
    for (int lane=0; lane<Lanes; ++lane) {
        const int slot=lane/4, q=lane%4;
        int tangent=0;
        for (int d=0; d<3; ++d) {
            points[d][lane]=x[d] + slot*0.03125*(d+1);
            if (d!=dim)
                points[d][lane] += (q & (1 << tangent++) ? 1.0 : -1.0)/(4*std::sqrt(3.0));
        }
        constexpr double omega=0.125;
        face_speed[lane]=dim==0 ? -omega*points[1][lane] : dim==1 ? omega*points[0][lane] : 0.0;
        for (int f=0; f<fields; ++f) {
            left[slot][4*f+q]=face[lane].left[f];
            right[slot][4*f+q]=face[lane].right[f];
        }
    }
    unitiger_riemann::fallback_counts counts{7,11}, expected_counts=counts;
    if constexpr (preferred == method::hll) {
        static_assert(Lanes == 4);
        unitiger_riemann::hll_face4(left[0].data(),right[0].data(),fields,dim,points,face_speed,
            flux[0].data(),max_speed,&counts,energy);
    } else if constexpr (Lanes==4) {
        unitiger_riemann::hllc_face4(left[0].data(),right[0].data(),fields,dim,points,face_speed,
            flux[0].data(),max_speed,&counts,energy);
    } else {
        unitiger_riemann::hllc_face8({left[0].data(),left[1].data()},{right[0].data(),right[1].data()},
            fields,dim,points,face_speed,{flux[0].data(),flux[1].data()},max_speed,&counts,energy);
    }
    for (int lane=0; lane<Lanes; ++lane) {
        const auto& [ul,ur,expected_method]=face[lane];
        const vec point{points[0][lane],points[1][lane],points[2][lane]};
        const auto& packed=flux[lane/4];
        auto scalar=ul;
        double sl,sr;
        const auto used=unitiger_riemann::face_flux<3,phys,state,preferred>(ul, ur, dim, point, face_speed[lane], scalar, sl, sr, energy);
        const auto expected = preferred == method::hll && expected_method == method::hllc ? method::hll : expected_method;
        if (used!=expected) throw std::runtime_error("Incorrect scalar branch in SIMD test fixture");
        expected_counts.hll += preferred==method::hllc && used==method::hll;
        expected_counts.exact += used==method::exact;
        near("SIMD point CFL speed",max_speed[lane],std::max(-sl,sr));
        for (int f=0; f<fields; ++f) near("SIMD point flux",packed[4*f+lane%4],scalar[f]);
        const int q = lane%4;
        double species_mass = 0.0;
        for (int f=phys::spc_i; f<fields; ++f) species_mass += packed[4*f+q];
        if (energy == energy_flux::gas_only && packed[4*phys::rho_i+q] != species_mass)
            throw std::runtime_error("Production density flux differs from its numerical species sum");
        const double mean_phi = 0.5*(ul[phys::pot_i]/ul[0]+ur[phys::pot_i]/ur[0]);
        near("pointwise shared potential", packed[4*phys::pot_i+q], packed[4*phys::rho_i+q]*mean_phi);
        if (energy == energy_flux::gas_only) {
            auto no_potential_left = ul, no_potential_right = ur;
            no_potential_left[phys::pot_i] = no_potential_right[phys::pot_i] = 0;
            auto reference = ul;
            unitiger_riemann::face_flux<3,phys,state,preferred>(no_potential_left,no_potential_right,dim,point,
                face_speed[lane],reference,sl,sr);
            near("separate gas energy",packed[4*phys::egas_i+lane%4],reference[phys::egas_i]);
        }
        if (ul==ur && used!=method::exact) {
            double kinetic=0.0;
            for (int d=0; d<3; ++d) kinetic+=0.5*ul[phys::sx_i+d]*ul[phys::sx_i+d]/ul[phys::rho_i];
            double p = (phys::fgamma_-1)*(ul[phys::egas_i]-kinetic);
            if (phys::A_ != 0.0 || phys::IPR_RC_ != 0.0) {
                double v, c;
                phys::to_prim(ul,p,v,c,dim);
            }
            const auto expected=physical_flux(ul,p,dim,face_speed[lane],point,energy);
            for (int f=0; f<fields; ++f) near("SIMD uniform ALE flux",packed[4*f+lane%4],expected[f]);
        }
    }
    if (counts.hll!=expected_counts.hll || counts.exact!=expected_counts.exact)
        throw std::runtime_error("SIMD face counted the wrong fallback lanes");
}

void compare_four_lanes(const std::array<face_case,4>& face, int dim) {
    for (auto formulation : {energy_flux::gas_only, energy_flux::gas_plus_potential}) {
        compare_lanes<4>(face,dim,formulation);
        compare_lanes<4,method::hll>(face,dim,formulation);
    }
}

void compare_two_faces(const std::array<face_case,4>& a, const std::array<face_case,4>& b, int dim) {
    for (auto formulation : {energy_flux::gas_only, energy_flux::gas_plus_potential})
        compare_lanes<8>({a[0],a[1],a[2],a[3], b[0],b[1],b[2],b[3]},dim,formulation);
}

void check_four_point_faces() {
    for (int dim=0; dim<3; ++dim) {
        const auto fluid=[dim](double rho, double pressure, double normal, double shear, double phi) {
            vec v{};
            v[dim]=normal;
            v[(dim+1)%3]=shear;
            auto u=make_state(rho, pressure, v, 1+0.25*shear, phi);
            if (phi>0) std::reverse(u.begin()+phys::spc_i,u.end());
            return u;
        };
        const auto sod_left=fluid(1.0, 1.0, 0.0, 0.25, -2.0);
        const auto sod_right=fluid(0.125, 0.1, 0.0, -0.5, 3.0);
        // Two supersonic lanes and both subsonic contact signs, all on one face.
        std::array<face_case,4> face{{
            {fluid(1.0,0.75,4.0,0.25,-2.0), fluid(0.5,0.9,3.5,-0.5,3.0), method::hllc},
            {fluid(1.0,0.75,-3.5,0.25,-2.0), fluid(0.5,0.9,-4.0,-0.5,3.0), method::hllc},
            {sod_left, sod_right, method::hllc},
            {sod_right, sod_left, method::hllc}
        }};
        std::array<face_case,4> uniform;
        for (int q=0; q<4; ++q) {
            // A large potential would erase the gas flux if subtracted after rounding.
            auto v=fluid(1+0.1*q,0.7+0.05*q,0.4-0.3*q,0.2*q,q == 0 ? 1e100 : -1.7+0.5*q);
            uniform[q]={v,v,method::hllc};
        }
        compare_two_faces(face,uniform,dim);
        compare_four_lanes(uniform, dim);
        compare_four_lanes(face, dim);

        // Turn just one lane into an expansion requiring HLL, then another
        // into a dual-energy rarefaction requiring the exact solver.
        face[0]={fluid(1,0.4,-1.5,0.25,-2), fluid(0.4,0.32,1.25,-0.125,1.5), method::hll};
        compare_four_lanes(face, dim);
        face[1]={fluid(1,gamma_gas-1,-1,0,-2), fluid(1,gamma_gas-1,1,0,3), method::exact};
        face[1].left[phys::egas_i]=face[1].right[phys::egas_i]=0.5;
        for (int i=0; i<4; ++i) {
            compare_four_lanes(face, dim);
            compare_two_faces(face,uniform,dim);
            compare_two_faces(uniform,face,dim);
            auto swapped=face;
            std::rotate(swapped.begin(),swapped.begin()+2,swapped.end());
            compare_two_faces(face,swapped,dim);
            std::rotate(face.begin(),face.begin()+1,face.end());
        }
    }
}

void check_nonideal_faces() {
    phys::set_mu({1,4,12,16,20},{1,2,6,8,10});
    for (bool ipr : {false,true}) {
        phys::set_degenerate_eos(ipr ? 0.0 : 0.1,1.0);
        phys::set_ideal_plus_rad_eos(1.0,ipr ? 0.25 : 0.0,1.e-14,50,false,0.0);
        // Equal pressure and velocity across a compositional contact. Each
        // side has its own material energy and mixture.
        const auto material=[&](double density, double p, double v, bool heavy) {
            auto u=make_state(density,1.0,{v,0.0,0.0},1.0,0.0);
            if (heavy) std::reverse(u.begin()+phys::spc_i,u.end());
            const double q=unitiger_eos::gas_coefficient<phys>(u,u.size());
            double internal,sound2;
            if (!unitiger_eos::from_pressure<phys>(density,p,q,internal,sound2))
                throw std::runtime_error("Invalid nonideal Riemann fixture");
            u[phys::egas_i]=internal+0.5*density*v*v;
            u[phys::tau_i]=ipr ? unitiger_eos::temperature<phys>(p,q,phys::IPR_RC_/3.) :
                std::pow(std::max(0.0,(p-unitiger_eos::cold_curve<phys>(density).p)/(gamma_gas-1)),1/gamma_gas);
            return u;
        };
        const auto left=material(1.0,1.0,0.25,false), right=material(0.625,1.0,0.25,true);
        auto scalar=left;
        double sl,sr;
        auto used=unitiger_riemann::face_flux<3,phys>(left,right,0,x,0.,scalar,sl,sr);
        if (used!=method::hllc) throw std::runtime_error("Nonideal contact did not use HLLC");
        const auto exact_contact=physical_flux(left,1.0,0,0.);
        for (std::size_t f=0; f<scalar.size(); ++f) near("nonideal contact",scalar[f],exact_contact[f]);
        std::array<face_case,4> face{{{left,right,method::hllc},{right,left,method::hllc},
                                    {left,left,method::hllc},{right,right,method::hllc}}};
        const auto common=face;
        // Expansion makes the approximate contact pressure negative. Initially
        // HLL can recover, then force its middle state below the material floor.
        auto expanding_l=material(1.,0.5,-1.25,false), expanding_r=material(1.,0.5,1.25,false);
        face[1]={expanding_l,expanding_r,method::hll};
        compare_four_lanes(face,0);
        if (ipr) {
            phys::IPR_eint_floor=expanding_l[phys::egas_i]-0.5*1.25*1.25;
        } else {
            expanding_l[phys::egas_i]=expanding_r[phys::egas_i]=0.;
        }
        face[1]={expanding_l,expanding_r,method::exact};
        compare_four_lanes(face,0);
        compare_two_faces(common,face,0);
        used=unitiger_riemann::face_flux<3,phys>(expanding_l,expanding_r,0,x,0.,scalar,sl,sr);
        if (used!=method::exact || !(scalar[phys::sx_i]>0. && scalar[phys::sx_i]<0.5))
            throw std::runtime_error("Nonideal two-rarefaction fallback failed");
        near("symmetric exact material mass flux",scalar[phys::rho_i],0.);
    }
    phys::set_degenerate_eos(0.,1.);
    phys::set_ideal_plus_rad_eos(0.,0.,1.e-14,50,false,0.);
}

void check_potential_shifts() {
    for (bool legacy : {false, true}) {
        const auto solve_point = [&](const state& ul, const state& ur) {
            vec point=x, grid_velocity{};
            state flux(ul);
            double am, ap;
            if (legacy) unitiger_riemann::legacy_weno_point<8,phys>(ul,ur,0,point,grid_velocity,flux,am,ap,
                energy_flux::gas_only);
            else unitiger_riemann::face_flux<3,phys>(ul,ur,0,point,0,flux,am,ap,energy_flux::gas_only);
            return flux;
        };
        auto ul = make_state(1.0, 1.0, {}, 1.0, -3.0);
        auto ur = ul;
        ur[phys::pot_i] = 8.0;
        const auto stationary = solve_point(ul,ur);
        near("stationary gas with potential jump",stationary[phys::pot_i],0.0);
        near("stationary mass",stationary[phys::rho_i],0.0);
        for (int q=0; q<4; ++q) {
            ul=make_state(0.85+0.33*q,1.25,{-0.5+0.3*q,0.2,0.0},1.0,-0.4-0.6*q);
            ur=make_state(0.23+0.05*q,0.66,{0.75-0.38*q,0.0,0.1},0.5,1.3+0.9*q);
            std::reverse(ur.begin()+phys::spc_i,ur.end());
            const auto f=solve_point(ul,ur);
            double density_flux=0;
            for (std::size_t s=phys::spc_i; s<f.size(); ++s) density_flux+=f[s];
            if (f[phys::rho_i] != density_flux) throw std::runtime_error("Species flux closure");
            near("moving shared potential",f[phys::pot_i],density_flux*0.5*
                (ul[phys::pot_i]/ul[0]+ur[phys::pot_i]/ur[0]));
            constexpr double shift=13.0;
            ul[phys::pot_i]+=shift*ul[0];
            ur[phys::pot_i]+=shift*ur[0];
            const auto shifted=solve_point(ul,ur);
            near("potential offset",shifted[phys::pot_i]-f[phys::pot_i],shift*density_flux);
            near("gas energy independent of potential offset",shifted[phys::egas_i], f[phys::egas_i]);
        }
    }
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
    phys::set_n_species(5);
    phys::update_n_field();
    check_potential_shifts();
    check_contacts_and_supersonic_fluxes();
    check_sod();
    check_hll_fallback();
    check_unselected_star();
    check_exact_fallback();
    check_collapsed_wave_speeds();
    check_exact_shock_and_vacuum();
    check_four_point_faces();
    check_nonideal_faces();
}

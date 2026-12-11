// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/pan_dg_oe.hpp"
#include "octotiger/unitiger/pan_dual_energy.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#if __has_include(<experimental/simd>)
#include <experimental/simd>
#endif

namespace {
using namespace octotiger::pan_dg;
using state = std::array<double,fields>;
constexpr double gamma_gas = 1.4;

void check(double actual, double expected) {
    if (!(std::abs(actual-expected) <= 2e-13*(1.0+std::abs(expected)))) {
        std::cerr << "expected " << expected << ", got " << actual << '\n';
        throw std::runtime_error("Pan DG numerical invariant failed");
    }
}

void check_basis() {
    for (int m=0; m<modes; ++m) {
        for (int k=0; k<modes; ++k) {
            double mass = 0.0;
            for (int a=0; a<nq; ++a)
                for (int b=0; b<nq; ++b)
                    for (int c=0; c<nq; ++c)
                        mass += 0.125*weight(a)*weight(b)*weight(c)
                            *basis(m,node(a),node(b),node(c))*basis(k,node(a),node(b),node(c));
            check(mass*inv_mass(m),m == k ? 1.0 : 0.0);
        }
        for (int axis=0; axis<3; ++axis) {
            // One-dimensional integration by parts at a generic transverse point.
            double x[3] = {-0.21,0.37,0.57}, integral = 0.0;
            for (int q=0; q<nq; ++q) {
                x[axis] = node(q);
                integral += weight(q)*derivative(m,axis,x[0],x[1],x[2]);
            }
            x[axis] = 1.0;
            const double right = basis(m,x[0],x[1],x[2]);
            x[axis] = -1.0;
            check(integral,right-basis(m,x[0],x[1],x[2]));
        }
    }
}

state conserved(double rho, double vel, double p, int axis) {
    state u{rho,0.,0.,0.,p/(gamma_gas-1.)+0.5*rho*vel*vel};
    u[axis+1] = rho*vel;
    return u;
}

void check_fluxes() {
    for (int axis=0; axis<3; ++axis) {
        for (double vel: {-3.,-0.5,0.,0.5,3.}) {
            const auto l = conserved(0.7,vel,1.,axis);
            const auto r = conserved(1.4,vel,1.,axis);
            state f, expected;
            hllc(l.data(),r.data(),axis,gamma_gas,f.data());
            flux(vel >= 0 ? l.data() : r.data(),axis,gamma_gas,expected.data());
            for (int i=0; i<fields; ++i) check(f[i],expected[i]);
        }

        const auto l = conserved(1.,0.,1.,axis), r = conserved(0.125,0.,0.1,axis);
        state f;
        hllc(l.data(),r.data(),axis,gamma_gas,f.data());
        // Davis bounds for Sod give contact speed 0.8/sqrt(1.4), rho*=7/11,
        // p*=1/5 and E*=167/110. The other momenta have zero flux.
        const double contact = 0.8/std::sqrt(gamma_gas);
        check(f[0],(7./11.)*contact);
        for (int d=0; d<3; ++d)
            check(f[d+1],d == axis ? (7./11.)*contact*contact+0.2 : 0.0);
        check(f[4],contact*(167./110.+0.2));
    }
}

void check_dual_energy() {
    constexpr double sw=0.001, gamma=2, tau=0.5, rho=1;
    check(dual_internal_energy(2.0,1.0,tau,gamma,sw),1.0);
    check(dual_internal_energy(1.0001,1.0,tau,gamma,sw),tau*tau);
    check(dual_internal_energy(-1.0,0.0,tau,gamma,sw),tau*tau);
    for (int axis=0;axis<3;++axis) for (double velocity:{-3.,-0.25,0.,0.25,3.}) {
        std::array<double,fields+1> state{rho,0,0,0,-1.0,tau}, flux;
        state[axis+1]=rho*velocity;
        const double pressure=(gamma-1)*tau*tau;
        dual_hllc(state.data(),state.data(),axis,gamma,sw,flux.data());
        check(flux[0],rho*velocity);
        check(flux[axis+1],rho*velocity*velocity+pressure);
        check(flux[4],velocity*(state[4]+pressure));
        check(flux[5],velocity*tau);
    }
}

void check_damping() {
    for (int m=0; m<modes; ++m)
        check(mode_index(degree(m,0),degree(m,1),degree(m,2)),m);
    std::array<double,modes*fields> left{}, right{};
    left[0]=right[0]=1.0; left[4*modes]=right[4*modes]=2.5;
    const double inv[fields]={1.,0.,0.,0.,0.};
    for (int axis=0; axis<3; ++axis) {
        // The same global linear polynomial on two adjacent cells meets
        // continuously on their shared face, including its first derivative.
        left[0]=1.0; right[0]=1.5;
        left[1+axis]=right[1+axis]=0.25;
        double s[4];
        face_sigma(left.data(),right.data(),1,axis,inv,s);
        for (double value:s) check(value,0.0);

        // Reverse the right slope; the value matches, its first derivative
        // jumps by 1/2 on the reference element and higher jumps vanish.
        right[1+axis]=-0.25; right[0]=1.0;
        face_sigma(left.data(),right.data(),1,axis,inv,s);
        check(s[0],0.0); check(s[1],0.5*oe_scale(1)); check(s[2],0.0); check(s[3],0.0);
        left[1+axis]=right[1+axis]=0.0;
    }
    for (int m=1; m<modes; ++m) left[m]=0.01;
    const double rates[]={0.5,1.0,1.5,2.0};
    damp_rates(left.data(),1,0.25,rates);
    check(left[0],1.0); check(left[4*modes],2.5);
    for (int m=1; m<modes; ++m) {
        const int d=degree(m,0)+degree(m,1)+degree(m,2);
        double rate=0.0;
        for (int k=0; k<=d; ++k) rate+=rates[k];
        check(left[m],0.01*std::exp(-0.25*rate));
    }
}

void check_positivity() {
    // A density undershoot on the x face and a kinetic-energy overshoot on
    // the y face require different bounds. One conservative factor must
    // satisfy both constraints at every integration point.
    std::array<double,modes*fields> cell{};
    cell[0]=1.0; cell[4*modes]=2.5;
    cell[1]=1.6; cell[modes+2]=8.0;
    const auto before=cell;
    apply_positivity(cell.data(),1,gamma_gas);
    const double theta=cell[1]/before[1];
    if (!(theta>0.0 && theta<1.0)) throw std::runtime_error("expected active positivity limiter");
    for (int f=0; f<fields; ++f) {
        check(cell[f*modes],before[f*modes]);
        for (int m=1; m<modes; ++m) check(cell[f*modes+m],theta*before[f*modes+m]);
    }
    for (int q=0; q<quadrature_points; ++q) {
        double x[3];
        state u{};
        quadrature_position(q,x);
        for (int f=0; f<fields; ++f)
            for (int m=0; m<modes; ++m)
                u[f]+=basis(m,x[0],x[1],x[2])*cell[f*modes+m];
        if (!admissible_mean(u.data(),gamma_gas)) throw std::runtime_error("inadmissible limited point");
    }
    const auto limited=cell;
    apply_positivity(cell.data(),1,gamma_gas);
    for (int f=0; f<fields*modes; ++f) check(cell[f],limited[f]);

    // Negative pressure in the conserved mean cannot be repaired by scaling
    // higher modes. Reject the input before any component changes.
    cell[4*modes]=-1.0;
    const auto invalid=cell;
    try {
        apply_positivity(cell.data(),1,gamma_gas);
        throw std::runtime_error("expected invalid mean rejection");
    } catch (const std::domain_error&) {
        if (invalid!=cell) throw std::runtime_error("invalid cell was modified");
    }
}

void check_planar_damping() {
    using namespace octotiger::pan_dg;
    constexpr int n=2, cells=n*n*n;
    std::array<double,fields*modes*cells> planar{};
    for (int c=0; c<cells; ++c) {
        planar[c]=1.0;
        planar[cells+c]=0.01; // identical piecewise-linear x density in every transverse plane
        planar[4*modes*cells+c]=2.5;
    }
    auto damped=planar;
    apply_oe(damped.data(),n,1.0,gamma_gas,0.05);
    const state mean={1.,0.,0.,0.,2.5};
    const double acoustic_momentum=oe_reference_scale(2,mean.data(),gamma_gas);
    check(acoustic_momentum,std::sqrt(gamma_gas));

    // A transverse slope at floating-point roundoff must leave the physical
    // planar modes unchanged. A small resolved shear still drives the sensor.
    for (double amplitude : {2.e-16,1.e-10}) {
        auto perturbed=planar;
        for (int c=0; c<cells; ++c)
            perturbed[(2*modes+2)*cells+c]=amplitude*acoustic_momentum;
        apply_oe(perturbed.data(),n,1.0,gamma_gas,0.05);
        for (int c=0; c<cells; ++c) {
            if (amplitude<1.e-15) check(perturbed[cells+c],damped[cells+c]);
            else if (!(perturbed[cells+c] < 0.999*damped[cells+c]))
                throw std::runtime_error("resolved transverse shear did not contribute to OE damping");
        }
    }
}

#if __has_include(<experimental/simd>)
void check_simd() {
    using pack = std::experimental::fixed_size_simd<double,4>;
    for (int axis=0; axis<3; ++axis) {
        pack l[fields], r[fields], f[fields];
        state expected[4];
        for (int i=0; i<4; ++i) {
            // Both exterior regions and both star regions occur in one pack.
            const double vel[] = {-5.0,-0.8,0.7,5.1};
            auto left = conserved(0.9,vel[i],1.3,axis);
            auto right = conserved(1.2,vel[i]+0.04,1.6,axis);
            left[(axis+1)%3+1] = 0.14;
            right[(axis+1)%3+1] = -0.22;
            hllc(left.data(),right.data(),axis,gamma_gas,expected[i].data());
            for (int k=0; k<fields; ++k) { l[k][i]=left[k]; r[k][i]=right[k]; }
        }
        hllc(l,r,axis,gamma_gas,f);
        for (int i=0; i<4; ++i)
            for (int k=0; k<fields; ++k) check(f[k][i],expected[i][k]);
    }
}
#endif
}

int main() {
    check_basis();
    check_fluxes();
    check_dual_energy();
    check_damping();
    check_positivity();
    check_planar_damping();
#if __has_include(<experimental/simd>)
    check_simd();
#endif
}

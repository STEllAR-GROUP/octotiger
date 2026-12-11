// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/pan_dg.hpp"
#include "octotiger/unitiger/pan_dg_gravity.hpp"

#include <cmath>
#include <iostream>

namespace {
using namespace octotiger::pan_dg;
constexpr double gamma_gas = 1.4, velocity = 0.25, dt = 2e-7;

// Two moving density harmonics give a nonconstant field-energy flux. At
// t=0 the gas pressure and velocity are uniform, so the gas energy equation
// gives dE/dt - (u^2/2) d(rho)/dt = -rho*u*dphi/dx pointwise.
double work_error(int n) {
    const auto cells = cell_count(n), count = modes*cells;
    const double dx = 2.0/n, pi = std::acos(-1.0), kinetic = 0.5*velocity*velocity;
    auto state = allocate_field(fields*count), equilibrium = allocate_field(count);
    auto exact_work = allocate_field(n);
    for (int i=0; i<n; ++i) {
        double density[nq], work=0;
        for (int q=0; q<nq; ++q) {
            const double x = -1.0+(i+0.5*(1+node(q)))*dx;
            const double phase = 2*pi*x+0.4;
            density[q] = 1.0+0.1*std::cos(pi*x)+0.04*std::cos(phase);
            // For 4 pi G=1, phi_xx=rho-1 with periodic boundaries.
            const double grad_phi = (0.1*std::sin(pi*x)+0.02*std::sin(phase))/pi;
            work -= 0.5*weight(q)*density[q]*velocity*grad_phi;
        }
        exact_work[i] = work;
        for (int m=0; m<modes; ++m) {
            double rho=0;
            if (degree(m,1)==0 && degree(m,2)==0)
                for (int q=0; q<nq; ++q)
                    rho += 0.5*inv_mass(m)*weight(q)*legendre(degree(m,0),node(q))*density[q];
            for (int yz=0; yz<n*n; ++yz) {
                const auto j = m*cells+i*n*n+yz;
                equilibrium[j] = double(m==0);
                state[j] = rho;
                state[count+j] = velocity*rho;
                state[2*count+j] = state[3*count+j] = 0;
                state[4*count+j] = (m==0 ? 1.0/(gamma_gas-1.0) : 0.0)+kinetic*rho;
            }
        }
    }
    advance_gravity_simd(state.get(),equilibrium.get(),equilibrium.get(),
        n,dx,gamma_gas,1.0,dt,1,1);
    double error=0;
    for (std::size_t c=0; c<cells; ++c) {
        const double measured = (state[4*count+c]-kinetic*state[c]-1.0/(gamma_gas-1.0))/dt;
        error += std::abs(measured-exact_work[c/(n*n)]);
    }
    return error/cells;
}
}

int main() {
    const double coarse=work_error(4), fine=work_error(8);
    std::cout << "Mean absolute gravitational work error: " << coarse << " -> " << fine << '\n';
    return (fine < 7e-8 && fine < 0.5*coarse) ? 0 : 1;
}

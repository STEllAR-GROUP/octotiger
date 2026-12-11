// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/pan_ader.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>

namespace a=octotiger::pan_dg::ader4;

// Nonlinear, explicitly time-dependent ODE with exact solution 1/(2-t).
// y'=y^2 + sin(t)*(y-1/(2-t)) exercises both state and stage time.
double error(int steps) {
    double base=0.5,rhs;
    std::array<double,a::nodes> node;
    const double dt=1./steps;
    for (int k=0;k<steps;++k) {
        a::step([&](int i,double tau,bool) {
            const double t=(k+tau)*dt, u=i<0 ? base : node[i];
            rhs=u*u+std::sin(t)*(u-1/(2-t));
            if (i>=0) node[i]=rhs;
        },[&](a::operation op) {
            if (op==a::operation::correct) base=a::correct(base,dt,node.data());
            else if (op==a::operation::seed) {
                for (int i=0;i<a::nodes;++i) node[i]=a::seed(base,dt,rhs,i);
            } else {
                const auto rates=node;
                for (int i=0;i<a::nodes;++i) node[i]=a::predict(base,dt,rates.data(),i);
            }
        });
    }
    return std::abs(base-1.);
}

// Independently evaluate the four weak temporal equations in a Legendre
// test basis, including the upwind initial jump and cubic forcing.
double weak_error() {
    using namespace octotiger::pan_dg;
    std::array<double,4> rate{1.,-0.7,0.25,2.},u;
    const double base=0.6,end=a::correct(base,1.,rate.data());
    for (int i=0;i<4;++i) u[i]=a::predict(base,1.,rate.data(),i);
    double worst=0;
    for (int k=0;k<4;++k) {
        double residual=end-(k%2?-base:base);
        for (int i=0;i<4;++i) residual-=a::weight(i)*(2*legendre_derivative(k,node(i))*u[i]
            +legendre(k,node(i))*rate[i]);
        worst=std::max(worst,std::abs(residual));
    }
    return worst;
}

int main() {
    const double a8=error(8),a16=error(16),a32=error(32),weak=weak_error();
    std::printf("ADER errors %.3g %.3g %.3g, orders %.3f %.3f, weak residual %.3g\n",
        a8,a16,a32,std::log2(a8/a16),std::log2(a16/a32),weak);
    return !(weak<5e-14 && std::log2(a8/a16)>3.6 && std::log2(a16/a32)>3.8);
}

// Distributed under the Boost Software License, Version 1.0.
#pragma once
#include "octotiger/unitiger/pan_dg_numerics.hpp"

namespace octotiger::pan_dg::ader4 {
inline constexpr int nodes=4;
enum class operation { seed, predict, correct };

UNITIGER_HD constexpr double time(int i) { return 0.5*(1+pan_dg::node(i)); }
UNITIGER_HD constexpr double weight(int i) { return 0.5*pan_dg::weight(i); }

namespace detail {
// Weak DG in time on [0,1] with an upwind initial trace, as in
// Han Veiga, Öffner & Torlo, JSC 87 (2021), eqs. (10)-(13).
// https://doi.org/10.1007/s10915-020-01397-5
// For degree-k Legendre forcing the predictor is its integral. For k=3
// the exact integral contains (P4-P2)/14. Its cubic Radau projection
// replaces P4 by P3, preserving the endpoint and all moments through P2.
// This gives the entries of the inverse time stiffness times nodal mass.
struct time_matrix {
    double a[nodes][nodes]{};
    UNITIGER_HD constexpr time_matrix() {
        for (int i=0;i<nodes;++i) for (int j=0;j<nodes;++j) {
            const double x=pan_dg::node(i),y=pan_dg::node(j);
            const double p2=legendre(2,x),p3=legendre(3,x);
            a[i][j]=weight(j)*(time(i)+0.5*((p2-1)*y+
                (p3-x)*legendre(2,y)+(p3-p2)*legendre(3,y)));
        }
    }
};
}

UNITIGER_HD constexpr double seed(double base,double dt,double initial_rate,int i) {
    return base+(dt*time(i))*initial_rate;
}
UNITIGER_HD constexpr double predict(double base,double dt,const double rates[nodes],int i) {
    constexpr detail::time_matrix matrix{};
    double sum=0;
    for (int j=0;j<nodes;++j) sum+=matrix.a[i][j]*rates[j];
    return base+dt*sum;
}
UNITIGER_HD constexpr double correct(double base,double dt,const double rates[nodes]) {
    return base+dt*(weight(0)*(rates[0]+rates[3])+weight(1)*(rates[1]+rates[2]));
}

// evaluate(-1,0,false) computes the initial RHS. All other evaluations
// consume the indicated temporal predictor, replacing it with its RHS.
// For self-gravity both Poisson solves use the state at this node. Only
// the four corrector fluxes contribute to the time-integrated outflow.
// combine() converts all four rates to predictors in place, or uses them
// once in the final conservative quadrature. The initial Euler prediction
// has O(dt^2) error. Each subsequent Picard substitution gains an order.
template<class Evaluate,class Combine>
void step(Evaluate&& evaluate,Combine&& combine) {
    evaluate(-1,0.,false);
    combine(operation::seed);
    for (int sweep=0;sweep<2;++sweep) {
        for (int i=0;i<nodes;++i) evaluate(i,time(i),false);
        combine(operation::predict);
    }
    for (int i=0;i<nodes;++i) evaluate(i,time(i),true);
    combine(operation::correct);
}
}

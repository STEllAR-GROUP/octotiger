#pragma once

#include <array>

namespace cweno_lift {
// Ordinary monomials 1, x, y, x², xy, y², x³, x²y, xy², y³.
using Jet = std::array<double,10>;

inline Jet monomials(const Poly& w,int k) {
    const auto& c=w.c;
    return {c[0][k]-0.5*(c[3][k]+c[5][k]),
            c[1][k]-1.5*c[6][k]-0.5*c[8][k],
            c[2][k]-0.5*c[7][k]-1.5*c[9][k],
            1.5*c[3][k],c[4][k],1.5*c[5][k],
            2.5*c[6][k],1.5*c[7][k],1.5*c[8][k],2.5*c[9][k]};
}

// Taylor product through total degree three.
inline Jet product(const Jet& a,const Jet& b) {
    return {a[0]*b[0],
            a[0]*b[1]+a[1]*b[0],
            a[0]*b[2]+a[2]*b[0],
            a[0]*b[3]+a[1]*b[1]+a[3]*b[0],
            a[0]*b[4]+a[1]*b[2]+a[2]*b[1]+a[4]*b[0],
            a[0]*b[5]+a[2]*b[2]+a[5]*b[0],
            a[0]*b[6]+a[1]*b[3]+a[3]*b[1]+a[6]*b[0],
            a[0]*b[7]+a[1]*b[4]+a[2]*b[3]+a[3]*b[2]+a[4]*b[1]+a[7]*b[0],
            a[0]*b[8]+a[1]*b[5]+a[2]*b[4]+a[4]*b[2]+a[5]*b[1]+a[8]*b[0],
            a[0]*b[9]+a[2]*b[5]+a[5]*b[2]+a[9]*b[0]};
}
}

inline Poly lift_primitive(const Poly& w,const V& a,const V& bx,const V& by) {
    using namespace cweno_lift;
    const Jet rho=monomials(w,0), vx=monomials(w,1), vy=monomials(w,2);
    const Jet mx=product(rho,vx), my=product(rho,vy);
    const Jet mxvx=product(mx,vx), myvy=product(my,vy);
    // Through degree three, every monomial contributes to just one high
    // Legendre mode. Its remaining terms only affect the imposed P1 moments.
    constexpr std::array<double,7> to_legendre={2./3.,1.,2./3.,2./5.,2./3.,2./3.,2./5.};
    Poly q;
    for (int k=3;k<10;++k) {
        const double s=to_legendre[k-3];
        q.c[k]={w.c[k][0],s*mx[k],s*my[k],
                w.c[k][3]/(gamma_gas-1.)+0.5*s*(mxvx[k]+myvy[k])};
    }
    q.c[0]=a;
    q.c[1]=bx;
    q.c[2]=by;
    return q;
}

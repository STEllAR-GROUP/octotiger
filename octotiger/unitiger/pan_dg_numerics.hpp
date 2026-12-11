// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/device_math.hpp"

#include <cmath>
#include <type_traits>

namespace octotiger::pan_dg {

inline constexpr int modes = 20;
inline constexpr int fields = 5; // rho, rho*u, rho*v, rho*w, E
inline constexpr int nq = 4;

// Four-point Gauss–Legendre integration on [-1,1], exact through degree seven.
UNITIGER_HD constexpr double node(int q) {
    constexpr double outer = 0.86113631159405257522, inner = 0.33998104358485626480;
    return q < 2 ? (q == 0 ? -outer : -inner) : (q == 2 ? inner : outer);
}

UNITIGER_HD constexpr double weight(int q) {
    return q == 0 || q == 3 ? 0.34785484513745385737 : 0.65214515486254614263;
}

// Complete P3, ordered by total degree, then by decreasing x and y degree.
UNITIGER_HD constexpr int degree(int mode, int axis) {
    constexpr unsigned char exponents[modes][3] = {
        {0,0,0},
        {1,0,0}, {0,1,0}, {0,0,1},
        {2,0,0}, {1,1,0}, {1,0,1}, {0,2,0}, {0,1,1}, {0,0,2},
        {3,0,0}, {2,1,0}, {2,0,1}, {1,2,0}, {1,1,1}, {1,0,2},
        {0,3,0}, {0,2,1}, {0,1,2}, {0,0,3}
    };
    return exponents[mode][axis];
}

UNITIGER_HD constexpr double legendre(int n, double x) {
    return n < 2 ? (n == 0 ? 1.0 : x)
                 : (n == 2 ? (1.5*x*x - 0.5) : x*(2.5*x*x - 1.5));
}

UNITIGER_HD constexpr double legendre_derivative(int n, double x) {
    return n < 2 ? double(n) : (n == 2 ? 3.0*x : 7.5*x*x - 1.5);
}

UNITIGER_HD constexpr double basis(int mode, double x, double y, double z) {
    return legendre(degree(mode,0), x)*legendre(degree(mode,1), y)*legendre(degree(mode,2), z);
}

UNITIGER_HD constexpr double derivative(int mode, int axis, double x, double y, double z) {
    const int a = degree(mode,0), b = degree(mode,1), c = degree(mode,2);
    return (axis == 0 ? legendre_derivative(a,x) : legendre(a,x))
         * (axis == 1 ? legendre_derivative(b,y) : legendre(b,y))
         * (axis == 2 ? legendre_derivative(c,z) : legendre(c,z));
}

// Inverse diagonal mass under the cell-average inner product.
UNITIGER_HD constexpr double inv_mass(int mode) {
    return (2*degree(mode,0)+1)*(2*degree(mode,1)+1)*(2*degree(mode,2)+1);
}

template<class T, class Mask>
UNITIGER_HD inline T select(Mask mask, T yes, T no) {
    if constexpr (std::is_arithmetic_v<T>) {
        return mask ? yes : no;
    } else {
        where(mask,no) = yes;
        return no;
    }
}

template<class T>
UNITIGER_HD inline T pressure(const T* u, T inv_rho, double gamma) {
    return (gamma-1.0)*(u[4] - 0.5*inv_rho*(u[1]*u[1] + u[2]*u[2] + u[3]*u[3]));
}

template<class T>
UNITIGER_HD inline void flux_pressure(const T* u, int axis, T inv_rho, T p, T* f) {
    const T normal = u[axis+1]*inv_rho;
    f[0] = u[axis+1];
    for (int d=1; d<=3; ++d) f[d] = normal*u[d];
    f[axis+1] += p;
    f[4] = normal*(u[4]+p);
}

template<class T>
UNITIGER_HD inline void flux(const T* u, int axis, double gamma, T* f) {
    const T inv=T(1.0)/u[0];
    flux_pressure(u,axis,inv,pressure(u,inv,gamma),f);
}

// Pan et al., JCP 556 (2026) 114807, sect. 3.2, equations (3.4)-(3.7).
// The equilibrium pressure multipliers in (3.20) equal one for homogeneous
// Euler. Tangential velocity is continuous through each acoustic wave.
template<bool balanced,class T>
UNITIGER_HD inline void hllc_pressure(const T* l,const T* r,int axis,double gamma,T* f,
        T il,T ir,T dp_l,T dp_r,T reference,T momentum_background) {
    using std::sqrt;
    const T pl=reference+dp_l,pr=reference+dp_r;
    const T vl = l[axis+1]*il, vr = r[axis+1]*ir;
    const T cl = sqrt(gamma*pl*il), cr = sqrt(gamma*pr*ir);
    const T sl = select(vl-cl < vr-cr, vl-cl, vr-cr);
    const T sr = select(vl+cl > vr+cr, vl+cl, vr+cr);

    if constexpr (!balanced && std::is_arithmetic_v<T>) {
        if (sl >= 0.0) { flux_pressure(l,axis,il,pl,f); return; }
        if (sr <= 0.0) { flux_pressure(r,axis,ir,pr,f); return; }
    }

    const T ql = l[0]*(sl-vl), qr = r[0]*(sr-vr);
    const T contact = (dp_r-dp_l + ql*vl - qr*vr)/(ql-qr);
    const auto exterior = (sl >= 0.0) | (sr <= 0.0);
    const auto left = (sl >= 0.0) | ((sr > 0.0) & (contact >= 0.0));
    const T v = select(left,vl,vr), wave = select(left,sl,sr);
    const T q = select(left,ql,qr), p = select(left,pl,pr);
    const T delta = contact-v;
    const T pstar = p+q*delta;
    // Exterior SIMD lanes may have a coincident wave in unused star algebra.
    const T inv_jump = T(1.0)/select(exterior,T(1.0),wave-contact);
    const T mass = select(exterior,select(left,l[axis+1],r[axis+1]),q*inv_jump*contact);
    const T transport = mass*select(left,il,ir);
    for (int d=1; d<=3; ++d) f[d] = transport*select(left,l[d],r[d]);
    f[0] = mass;
    if constexpr (balanced)
        f[axis+1]=mass*select(exterior,v,contact)+select(left,dp_l,dp_r)
            +select(exterior,T(0.0),q*delta)+momentum_background;
    else f[axis+1] = mass*select(exterior,v,contact)+select(exterior,p,pstar);
    const T energy = select(left,l[4],r[4]);
    const T estar = ((wave-v)*energy-p*v+pstar*contact)*inv_jump;
    f[4] = select(exterior,v*(energy+p),contact*(estar+pstar));
}

template<class T>
UNITIGER_HD inline void hllc(const T* l,const T* r,int axis,double gamma,T* f) {
    const T il=T(1.0)/l[0],ir=T(1.0)/r[0];
    hllc_pressure<false>(l,r,axis,gamma,f,il,ir,pressure(l,il,gamma),pressure(r,ir,gamma),T(0.0),T(0.0));
}

} // namespace octotiger::pan_dg

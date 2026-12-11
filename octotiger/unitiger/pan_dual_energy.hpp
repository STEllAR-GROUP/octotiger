// Distributed under the Boost Software License, Version 1.0.
#pragma once
#include "octotiger/unitiger/pan_dg_numerics.hpp"

namespace octotiger::pan_dg {
// Octo-Tiger's entropy tracer is (internal energy density)^(1/gamma).
// The EOS switch uses gas energy after gravitational energy recovery.
template<class T>
UNITIGER_HD inline auto dual_uses_tau(T gas_energy,T kinetic,double sw1) {
    return gas_energy-kinetic<=sw1*gas_energy;
}

template<class T>
UNITIGER_HD inline T dual_internal_energy(T gas_energy,T kinetic,T tau,double gamma,double sw1) {
    const auto use_tau=dual_uses_tau(gas_energy,kinetic,sw1);
    using std::pow;
    if constexpr (std::is_arithmetic_v<T>)
        return use_tau ? pow(tau,gamma) : gas_energy-kinetic;
    else {
        if (none_of(use_tau)) return gas_energy-kinetic;
        return select(use_tau,pow(select(use_tau,tau,T(1.)),T(gamma)),gas_energy-kinetic);
    }
}

template<class T>
UNITIGER_HD inline T dual_pressure(const T* u,T inv,double gamma,double sw1) {
    const T kinetic=0.5*inv*(u[1]*u[1]+u[2]*u[2]+u[3]*u[3]);
    return (gamma-1)*dual_internal_energy(u[4],kinetic,u[5],gamma,sw1);
}

template<class T>
UNITIGER_HD inline void dual_flux(const T* u,int axis,T inv,T p,T* f) {
    flux_pressure(u,axis,inv,p,f);
    f[5]=u[axis+1]*inv*u[5];
}

template<class T>
UNITIGER_HD inline void dual_hllc(const T* l,const T* r,int axis,double gamma,double sw1,T* f) {
    const T il=T(1.)/l[0],ir=T(1.)/r[0];
    hllc_pressure<false>(l,r,axis,gamma,f,il,ir,dual_pressure(l,il,gamma,sw1),
        dual_pressure(r,ir,gamma,sw1),T(0.),T(0.));
    // A passive scalar shares the HLLC contact and the upwind mass flux.
    f[5]=f[0]*select(f[0]>=T(0.),l[5]*il,r[5]*ir);
}

template<class T>
UNITIGER_HD inline void dual_diode_flux(const T* u,int axis,bool high,double gamma,double sw1,T* f) {
    const T inv=T(1.)/u[0],p=dual_pressure(u,inv,gamma,sw1);
    dual_flux(u,axis,inv,p,f);
    const auto inward=(high ? u[axis+1] : -u[axis+1])<T(0.);
    for (int i=0;i<=fields;++i) f[i]=select(inward,i==axis+1 ? p : T(0.),f[i]);
}
}

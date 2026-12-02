// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/eos_thermo.hpp"

#include <algorithm>
#include <cmath>

namespace unitiger_weno::detail {

// The same frozen primitive Jacobian and field scales apply to one cell
// or to independent cells in SIMD lanes. Preserve the component sum order.
template<int D, class Phys, class Mean, class Coefficients, class Vel, class T, class Accumulate>
inline void project_components(const Mean& mean, const Coefficients& q, int nf,
        const Vel& velocity, T inv_rho, T specific_kinetic, T velocity_scale,
        T inv_internal, bool dual, Accumulate&& add_indicator) {
    using std::abs;
    using std::max;
    const auto& density = q[Phys::rho_i];
    add_indicator([&](int k) { return density[k]*inv_rho; });
    for (int d = 0; d < D; ++d) {
        add_indicator([&](int k) {
            return (q[Phys::sx_i+d][k] - velocity[d]*density[k])*velocity_scale;
        });
    }
    add_indicator([&](int k) {
        auto di = q[Phys::egas_i][k] + specific_kinetic*density[k];
        for (int d = 0; d < D; ++d) di -= velocity[d]*q[Phys::sx_i+d][k];
        // In the energy branch this is exactly delta(p)/p. With dual energy
        // active pressure depends on tau and di is an independent coordinate.
        return di*inv_internal;
    });
    const auto add_specific = [&](int f) {
        const auto concentration = mean[f]*inv_rho;
        // Auxiliary concentrations use their local magnitude with a one
        // code-unit reference floor; species mass fractions use unity.
        const auto scale = f < Phys::spc_i ? inv_rho/max(T(1.0),abs(concentration)) : inv_rho;
        add_indicator([&](int k) { return (q[f][k] - concentration*density[k])*scale; });
    };
    if (dual) {
        const auto dp_over_p = Phys::fgamma_/mean[Phys::tau_i];
        add_indicator([&](int k) { return q[Phys::tau_i][k]*dp_over_p; });
    } else {
        add_specific(Phys::tau_i);
    }
    add_specific(Phys::pot_i);
    // A translation changes total angular momentum by a cross momentum.
    // Its coefficients use the shared weights, but measuring them here
    // would make the Euler flux depend on the coordinate origin.
    for (int f = Phys::spc_i; f < nf; ++f) add_specific(f);
}

// Project the nonideal donor's material pressure differential. Each SIMD
// lane carries its own frozen branch (including the WD dual-energy switch).
template<int D, class Phys, class Mean, class Coefficients, class Vel, class T, class Accumulate>
inline void project_eos_components(const Mean& mean, const Coefficients& q, int nf,
        const Vel& vel, T irho, T specific_kinetic, const unitiger_eos::thermal_state<T>& eos,
        Accumulate&& add) {
    using std::abs;
    using std::sqrt;
    const T ip=T(1.)/eos.p, vscale=irho/sqrt(eos.sound2);
    const T u_scale=unitiger_eos::lanes<T>::choose(abs(mean[Phys::egas_i])>eos.p,
            abs(mean[Phys::egas_i]),eos.p);
    const auto& density=q[Phys::rho_i];
    const auto di=[&](int k) {
        T d=q[Phys::egas_i][k]+specific_kinetic*density[k];
        for (int a=0;a<D;++a) d-=vel[a]*q[Phys::sx_i+a][k];
        return d;
    };
    add([&](int k) { return density[k]*irho; });
    for (int a=0;a<D;++a)
        add([&](int k) { return (q[Phys::sx_i+a][k]-vel[a]*density[k])*vscale; });
    add([&](int k) {
        T dp=eos.dpdu*di(k)+eos.dpdrho*density[k]+eos.dpdtau*q[Phys::tau_i][k];
        if (Phys::IPR_RC_!=0.) {
            T dq(0.);
            for (int f=Phys::spc_i;f<nf;++f) dq+=q[f][k]/Phys::mu_[f-Phys::spc_i];
            dp+=eos.dpdq*Phys::IPR_IC_*dq;
        }
        return dp*ip;
    });
    const auto add_specific=[&](int f) {
        const T c=mean[f]*irho;
        const T scale=f<Phys::spc_i
            ? irho/unitiger_eos::lanes<T>::choose(abs(c)>1.,abs(c),T(1.)) : irho;
        add([&](int k) {return (q[f][k]-c*density[k])*scale;});
    };
    // The cold dual-energy branch and the IPR energy floor decouple gas
    // energy from pressure. Include that independent coordinate there.
    if (!unitiger_eos::lanes<T>::all(eos.dpdu!=0.))
        add([&](int k) {return unitiger_eos::lanes<T>::choose(eos.dpdu==0.,di(k)/u_scale,T(0.));});
    if (Phys::IPR_RC_!=0.) {
        // IPR stores temperature itself, so its primitive differential
        // has no density-concentration correction.
        const T temp=abs(mean[Phys::tau_i]);
        const T inv_scale=T(1.)/unitiger_eos::lanes<T>::choose(temp>1.,temp,T(1.));
        add([&](int k){return q[Phys::tau_i][k]*inv_scale;});
    } else add_specific(Phys::tau_i);
    add_specific(Phys::pot_i);
    for (int f=Phys::spc_i;f<nf;++f) add_specific(f);
}

} // namespace unitiger_weno::detail

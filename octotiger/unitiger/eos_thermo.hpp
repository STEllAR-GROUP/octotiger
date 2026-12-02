// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace unitiger_eos {

// Specialize only the mask operations when SIMD thermodynamics is requested.
template<class T> struct lanes;
template<> struct lanes<double> {
    static bool all(bool value) { return value; }
    static double choose(bool condition, double yes, double no) { return condition ? yes : no; }
};

template<class T>
struct cold_state { T p, e, h, dpdr; };

template<class Phys, class T>
inline cold_state<T> cold_curve(T rho) {
    using std::asinh;
    using std::cbrt;
    using std::sqrt;
    const T x = cbrt(rho/Phys::B_);
    const T x2 = x*x;
    const T g = sqrt(T(1.)+x2);
    const T h = (8.*Phys::A_/Phys::B_)*x2/(g+1.);
    // Integrate 8 A x^4 / sqrt(1+x^2) at small x. The closed form
    // subtracts O(x) terms to obtain an O(x^5) pressure.
    const auto small = x < 0.08;
    T p;
    if (!lanes<T>::all(!small)) {
        p = (8.*Phys::A_)*x*x2*x2*(0.2+x2*(-1./14.+x2*(1./24.+x2*(-5./176.
            +x2*(35./1664.+x2*(-21./1280.))))));
        if (!lanes<T>::all(small))
            p = lanes<T>::choose(small, p, Phys::A_*(x*(2.*x2-3.)*g+3.*asinh(x)));
    } else {
        p = Phys::A_*(x*(2.*x2-3.)*g+3.*asinh(x));
    }
    return {p, rho*h-p, h, (8./3.*Phys::A_/Phys::B_)*x2/g};
}

// Solve linear*T + quartic*T^4 = target. Scale the temperature by
// the tighter pure-component bound, placing the root in (0,1].
template<class T>
inline T temperature(T target, T linear, double quartic, double tolerance, int max_iterations) {
    using std::abs;
    using std::sqrt;
    const auto positive = target > 0.;
    const T energy = lanes<T>::choose(positive,target,T(1.));
    const T gas_bound = energy/linear, rad_bound = sqrt(sqrt(energy/quartic));
    const T scale = lanes<T>::choose(gas_bound < rad_bound,gas_bound,rad_bound);
    const T g = scale/gas_bound, r = scale/rad_bound;
    const T w = (r*r)*(r*r);
    // Newton from the upper bound stays above the positive root of this
    // convex polynomial. Keep the bracket for roundoff or stalled lanes.
    T lo(0.), hi(1.), x(1.);
    const double tol = std::max(8.*std::numeric_limits<double>::epsilon(),
        std::min(tolerance,1.e-14));
    auto converged = !positive;
    for (int iter=0; iter<max_iterations; ++iter) {
        const T x3=x*x*x, residual=x*(g+w*x3)-1.;
        converged = converged || (abs(residual) <= tol);
        if (lanes<T>::all(converged)) break;
        lo = lanes<T>::choose(residual < 0.,x,lo);
        hi = lanes<T>::choose(residual > 0.,x,hi);
        const T step = x-residual/(g+4.*w*x3);
        const T candidate = lanes<T>::choose((step>lo) && (step<hi),step,0.5*(lo+hi));
        x = lanes<T>::choose(converged,x,candidate);
    }
    const T result = lanes<T>::choose(positive,scale*x,T(0.));
    return lanes<T>::choose(converged && (target>=0.) && (linear>0.),result,
        T(std::numeric_limits<double>::quiet_NaN()));
}

template<class Phys, class T>
inline T temperature(T target,T linear,double quartic) {
    return temperature(target,linear,quartic,Phys::IPR_NR_tol,Phys::IPR_NR_maxiter);
}

template<class Phys, class State>
inline double gas_coefficient(const State& u, int nf) {
    if (Phys::IPR_RC_ == 0.) return 0.;
    double mixture = 0.;
    for (int f=Phys::spc_i; f<nf; ++f) mixture += u[f]/Phys::mu_[f-Phys::spc_i];
    return Phys::IPR_IC_*mixture;
}

// Recompute the auxiliary IPR temperature wherever a cell's conserved
// material energy, momentum or composition is replaced (also on AMR).
template<int D,class Phys,class FieldAt>
inline double cell_temperature(const FieldAt& field_at) {
    const double rho=field_at(Phys::rho_i);
    if (!(rho>0.)) return std::numeric_limits<double>::quiet_NaN();
    double kinetic=0., mixture=0.;
    for (int d=0; d<D; ++d) {
        const double m=field_at(Phys::sx_i+d);
        kinetic+=(0.5*m)*(m/rho);
    }
    for (int s=0; s<Phys::get_n_species(); ++s)
        mixture+=field_at(Phys::spc_i+s)/Phys::mu_[s];
    const double internal=field_at(Phys::egas_i)-kinetic;
    return temperature<Phys>(std::max(internal,Phys::IPR_eint_floor),
        Phys::IPR_IC_*mixture/(Phys::fgamma_-1.),Phys::IPR_RC_);
}

template<class T>
struct thermal_state {
    // Pressure derivatives use material internal energy density, density,
    // IPR gas coefficient and the auxiliary dual-energy field, in that order.
#ifdef NDEBUG
    T p, sound2, temperature, dpdu, dpdrho, dpdq, dpdtau;
    decltype(T{} < T{}) dual;
#else
    static constexpr double poison=std::numeric_limits<double>::signaling_NaN();
    T p{poison}, sound2{poison}, temperature{poison}, dpdu{poison};
    T dpdrho{poison}, dpdq{poison}, dpdtau{poison};
    decltype(T{} < T{}) dual{true};
#endif
};

template<class Phys, class T>
inline thermal_state<T> recover(T rho, T internal, T energy, T tau, T q) {
    using std::isfinite;
    using std::pow;
    using mask = decltype(rho < rho);
    const double gm1=Phys::fgamma_-1.;
    const T invalid(std::numeric_limits<double>::quiet_NaN());
    if (Phys::IPR_RC_ != 0.) {
        const T material=lanes<T>::choose(internal>=Phys::IPR_eint_floor,internal,T(Phys::IPR_eint_floor));
        const T t=temperature<Phys>(material,q/gm1,Phys::IPR_RC_);
        const T rad3=Phys::IPR_RC_*t*t*t, gas=q*t;
        const T p=gas+rad3*t/3.;
        const T dpdu=(q+4./3.*rad3)/(q/gm1+4.*rad3);
        const T dpdq=t*(1.-dpdu/gm1);
        // For fixed mass fractions, dq/drho=q/rho and du/drho=(u+p)/rho
        // along an isentrope. This form is regular at both pressure limits.
        const T sound2=(dpdq*q+dpdu*(material+p))/rho;
        return {lanes<T>::choose((rho>0.) && isfinite(internal) && isfinite(p),p,invalid),
            sound2,t,lanes<T>::choose(internal>=Phys::IPR_eint_floor,dpdu,T(0.)),T(0.),dpdq,T(0.),mask(false)};
    }
    const cold_state<T> cold=Phys::A_!=0. ? cold_curve<Phys>(rho)
        : cold_state<T>{T(0.),T(0.),T(0.),T(0.)};
    T thermal=internal-cold.e, dtau(0.);
    const auto dual=thermal<=Phys::de_switch_1*energy;
    if (!lanes<T>::all(!dual)) {
        const T positive_tau=lanes<T>::choose(tau>0.,tau,T(0.));
        thermal=lanes<T>::choose(dual,pow(positive_tau,Phys::fgamma_),thermal);
        dtau=lanes<T>::choose(dual,gm1*Phys::fgamma_*pow(positive_tau,gm1),T(0.));
    }
    const T dpdu=lanes<T>::choose(dual,T(0.),T(gm1));
    const T p=cold.p+gm1*thermal;
    return {lanes<T>::choose((rho>0.) && (tau>=0.) && (thermal>=0.) && isfinite(internal) && isfinite(energy) && isfinite(p),p,invalid),
        cold.dpdr+Phys::fgamma_*gm1*thermal/rho,T(0.),dpdu,cold.dpdr-dpdu*cold.h,
        T(0.),dtau,dual};
}

// A dual-energy WD donor can carry a resolved thermal energy different from
// tau^gamma. Its specific difference travels with the reconstructed density.
// A subcold conservative energy belongs to the cell's gravity/dual-energy
// bookkeeping and supplies no negative thermal energy to a Riemann problem.
template<class Phys,class T>
inline T wd_trace_mismatch(T rho,T thermal,T tau) {
    using std::pow;
    if (lanes<T>::all(thermal<0.)) return T(0.);
    const T tracer=lanes<T>::all(tau==0.) ? T(0.) : pow(tau,Phys::fgamma_);
    return lanes<T>::choose(thermal>=0.,(thermal-tracer)/rho,T(0.));
}

template<class Phys,class T>
inline T wd_trace_energy(T rho,T kinetic,T tau,T mismatch) {
    using std::isfinite;
    using std::pow;
    const T tracer=lanes<T>::all(tau==0.) ? T(0.) : pow(tau,Phys::fgamma_);
    const T thermal=tracer+rho*mismatch;
    const T energy=kinetic+cold_curve<Phys>(rho).e+lanes<T>::choose(thermal<0.,T(0.),thermal);
    if (!lanes<T>::all((rho>0.) && isfinite(rho) && (tau>=0.) && isfinite(energy)))
        throw std::domain_error("Invalid cold white-dwarf face state");
    return energy;
}

template<class Phys, class T>
inline auto admissible_internal(T rho, T internal, T energy) {
    using std::abs;
    using std::isfinite;
    if (Phys::A_ != 0.) {
        const T cold=cold_curve<Phys>(rho).e;
        const T tolerance=32.*std::numeric_limits<double>::epsilon()*(abs(energy)+abs(cold));
        return (rho>0.) && isfinite(internal) && (internal>=cold-tolerance);
    }
    if (Phys::IPR_RC_ != 0.)
        return (rho>0.) && isfinite(internal) && (internal>=Phys::IPR_eint_floor) && (internal>0.);
    return (rho>0.) && isfinite(internal) && (internal>0.);
}

// A donor already using the dual-energy rescue or an IPR floor can carry
// a conservative energy deficit. Bound that deficit per unit mass across
// a conservative reconstruction while strictly limiting a physical donor.
template<class Phys, class T>
inline T specific_deficit(T rho,T internal) {
    const T floor=Phys::A_!=0. ? cold_curve<Phys>(rho).e : T(Phys::IPR_eint_floor);
    return lanes<T>::choose(internal<floor,(internal-floor)/rho,T(0.));
}
template<class Phys, class T>
inline auto admissible_trace(T rho,T internal,T energy,T min_specific,T upper_floor) {
    using std::abs;
    using std::isfinite;
    const T effective=internal-rho*min_specific;
    const auto finite=(rho>0.) && isfinite(internal);
    // e_cold increases with density. One cold evaluation at the maximum
    // output density bounds every face/child in a warm, smooth donor.
    if (Phys::A_!=0. && !lanes<T>::all(effective>=upper_floor)) {
        const T floor=cold_curve<Phys>(rho).e;
        const T tol=32.*std::numeric_limits<double>::epsilon()*(abs(energy)+abs(floor));
        return finite && (effective>=floor-tol);
    }
    return finite && (effective>=upper_floor-
        32.*std::numeric_limits<double>::epsilon()*(abs(energy)+abs(upper_floor)));
}

template<class Phys>
inline bool from_pressure(double rho,double p,double q,double& internal,double& sound2) {
    if (!(rho>0. && p>=0. && std::isfinite(rho) && std::isfinite(p))) return false;
    const double gm1=Phys::fgamma_-1.;
    if (Phys::IPR_RC_!=0.) {
        const double t=temperature<Phys>(p,q,Phys::IPR_RC_/3.);
        const double gas=q*t, rad3=Phys::IPR_RC_*t*t*t;
        internal=gas/gm1+rad3*t;
        const double dpdu=(q+4./3.*rad3)/(q/gm1+4.*rad3);
        sound2=(gas*(1.-dpdu/gm1)+dpdu*(internal+p))/rho;
    } else if (Phys::A_!=0.) {
        const auto cold=cold_curve<Phys>(rho);
        const double eps=32.*std::numeric_limits<double>::epsilon()*(cold.p+p);
        if (p<cold.p-eps) return false;
        const double thermal=std::max(0.,p-cold.p);
        internal=cold.e+thermal/gm1;
        sound2=cold.dpdr+Phys::fgamma_*thermal/rho;
    } else {
        internal=p/gm1;
        sound2=Phys::fgamma_*p/rho;
    }
    return std::isfinite(internal) && std::isfinite(sound2);
}
} // namespace unitiger_eos

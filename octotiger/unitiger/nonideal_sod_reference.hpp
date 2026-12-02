// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/contact_reference.hpp"
#include "octotiger/unitiger/riemann_exact_eos.hpp"

#include <boost/math/quadrature/gauss.hpp>
#include <limits>

namespace unitiger_sod {

template<class Phys>
state material_state(double rho, double velocity, double pressure, double gas_per_mass) {
    double internal,sound2;
    if (!unitiger_eos::from_pressure<Phys>(rho,pressure,rho*gas_per_mass,internal,sound2))
        throw std::domain_error("Planar reference primitive outside the EOS domain");
    return {rho,rho*velocity,internal+0.5*rho*velocity*velocity};
}

inline state mixed_mean(double fraction,const state& left,const state& right) {
    return {fraction*left.density+(1.-fraction)*right.density,
        fraction*left.momentum+(1.-fraction)*right.momentum,
        fraction*left.energy+(1.-fraction)*right.energy};
}

template<class Phys>
class nonideal_sod_reference {
    using model=unitiger_riemann::exact_eos_detail::adiabat<Phys>;
    model left_eos,right_eos;
    unitiger_riemann::exact_eos_detail::riemann_solution<model> solution;
    state left,right,previous;
    double previous_x=std::numeric_limits<double>::quiet_NaN(), previous_t=previous_x;

    state integral(double x,double time) const {
        // For a self-similar Euler solution d(x U - t F)/dx = U. The
        // antiderivative is continuous across shocks by the jump conditions.
        const auto s=solution.sample(x/time);
        const double shift=x-time*s.velocity, momentum=s.rho*s.velocity;
        const double energy=s.internal+0.5*momentum*s.velocity;
        return {shift*s.rho,shift*momentum-time*s.pressure,shift*energy-time*s.pressure*s.velocity};
    }
public:
    explicit nonideal_sod_reference(double gas_per_mass)
      : left_eos(1.,1.,gas_per_mass),right_eos(0.125,0.1,0.125*gas_per_mass),
        solution(1.,0.,1.,left_eos,0.125,0.,0.1,right_eos),
        left(material_state<Phys>(1.,0.,1.,gas_per_mass)),
        right(material_state<Phys>(0.125,0.,0.1,gas_per_mass)),previous(left) {}
    nonideal_sod_reference(const nonideal_sod_reference&)=delete;
    nonideal_sod_reference& operator=(const nonideal_sod_reference&)=delete;

    state average(double lo,double hi,double time) {
        const double dx=unitiger_contact::detail::width(lo,hi,time);
        if (time==0.) return mixed_mean(std::clamp(-lo/dx,0.,1.),left,right);
        const state a=lo==previous_x && time==previous_t ? previous : integral(lo,time);
        previous=integral(hi,time);
        previous_x=hi;
        previous_t=time;
        return {(previous.density-a.density)/dx,(previous.momentum-a.momentum)/dx,
            (previous.energy-a.energy)/dx};
    }
};

template<class Phys>
class nonideal_contact_reference {
    double gas_per_mass;
    state left,right;
public:
    explicit nonideal_contact_reference(double gas)
      : gas_per_mass(gas),left(material_state<Phys>(1.,unitiger_contact::velocity,1.,gas)),
        right(material_state<Phys>(0.5,unitiger_contact::velocity,1.,gas)) {}
    state jump(double lo,double hi,double time) const {
        const double dx=unitiger_contact::detail::width(lo,hi,time);
        return mixed_mean(std::clamp((unitiger_contact::velocity*time-lo)/dx,0.,1.),left,right);
    }
    state wave(double lo,double hi,double time) const {
        using namespace unitiger_contact;
        const auto mean=wave_average(lo,hi,time);
        // Unlike a gamma gas, EOS energy at fixed pressure can be nonlinear
        // in rho. Integrate energy itself, preserving the analytic sine mean
        // for mass and momentum. Cells in the study span at most 1/16 cycle.
        const double mid=0.5*(lo+hi),radius=0.5*(hi-lo),twopi=2.*std::acos(-1.);
        const double energy=0.5*boost::math::quadrature::gauss<double,10>::integrate([&](double z){
            const double rho=1.+amplitude*std::sin(twopi*(mid+radius*z-velocity*time));
            return material_state<Phys>(rho,velocity,pressure,gas_per_mass).energy;
        });
        return {mean.density,mean.momentum,energy};
    }
};

} // namespace unitiger_sod

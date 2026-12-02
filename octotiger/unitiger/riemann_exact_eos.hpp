// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/eos_thermo.hpp"

#include <boost/math/quadrature/gauss_kronrod.hpp>
#include <boost/math/tools/toms748_solve.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace unitiger_riemann {

struct eos_sample {
    double rho, velocity, pressure;
    bool left;
    double internal; // material internal energy per volume
};

namespace exact_eos_detail {

struct state {
    double rho, p, internal, sound;
};

// At fixed composition an EOS supplies energy(rho,p) for the shock Hugoniot
// and its isentrope through the incoming state for the rarefaction integral.
template<class Phys>
class adiabat {
    double rho0, gas_per_mass, thermal0, temperature0, rad_entropy_ratio;
public:
    adiabat(double rho, double p, double q)
      : rho0(rho), gas_per_mass(q/rho), thermal0(p), temperature0(0.), rad_entropy_ratio(0.) {
        if (Phys::A_!=0.) {
            thermal0=std::max(0.,p-unitiger_eos::cold_curve<Phys>(rho).p);
        } else if (Phys::IPR_RC_!=0.) {
            temperature0=unitiger_eos::temperature<Phys>(p,q,Phys::IPR_RC_/3.);
            // Three times radiation entropy density divided by the gas heat capacity density.
            rad_entropy_ratio=(4.*Phys::IPR_RC_*(Phys::fgamma_-1.)/q)
                *temperature0*temperature0*temperature0;
        }
    }

    bool from_pressure(double rho, double p, state& s) const {
        double internal, sound2;
        if (!unitiger_eos::from_pressure<Phys>(rho,p,gas_per_mass*rho,internal,sound2)
            || !(sound2>0.)) return false;
        s={rho,p,internal,std::sqrt(sound2)};
        return true;
    }

    state isentropic(double density_ratio) const {
        if (density_ratio==0.) return {0.,0.,0.,0.};
        const double rho=rho0*density_ratio, gm1=Phys::fgamma_-1.;
        if (Phys::IPR_RC_==0.) {
            const auto cold=Phys::A_!=0. ? unitiger_eos::cold_curve<Phys>(rho)
                : unitiger_eos::cold_state<double>{0.,0.,0.,0.};
            const double thermal=thermal0*std::pow(density_ratio,Phys::fgamma_);
            return {rho,cold.p+thermal,cold.e+thermal/gm1,
                std::sqrt(cold.dpdr+Phys::fgamma_*thermal/rho)};
        }
        // Equate specific entropy cv*log(T) - R/mu*log(rho) + 4a*T^3/(3rho).
        // In b=log[(T/T0)^3/(rho/rho0)] this is monotone on the interval
        // between 0 and rhs, including the gas- and radiation-dominated limits.
        const double log_rho=std::log(density_ratio);
        const double rhs=(3.*gm1-1.)*log_rho;
        double b=0.;
        if (rhs!=0.) {
            double lo=std::min(rhs,0.), hi=std::max(rhs,0.);
            b=rhs/(1.+rad_entropy_ratio);
            for (int i=0; i<80; ++i) {
                const double residual=b+rad_entropy_ratio*std::expm1(b)-rhs;
                if (std::abs(residual)<=8.*std::numeric_limits<double>::epsilon()*std::abs(rhs)) break;
                if (residual<0.) lo=b;
                else hi=b;
                const double trial=b-residual/(1.+rad_entropy_ratio*std::exp(b));
                b=trial>lo && trial<hi ? trial : 0.5*(lo+hi);
                if (i==79) throw std::runtime_error("IPR isentropic temperature solve failed");
            }
        }
        const double t=temperature0*std::exp((log_rho+b)/3.);
        const double gas=(gas_per_mass*rho)*t;
        const double radiation=(Phys::IPR_RC_/3.)*t*t*t*t;
        const double scaled_derivative=gas+4.*radiation;
        const double c2=(gas+scaled_derivative*(scaled_derivative/(gas/gm1+12.*radiation)))/rho;
        return {rho,gas+radiation,gas/gm1+3.*radiation,std::sqrt(c2)};
    }
};

template<class F>
double root(F&& f, double lo, double hi, double flo, double fhi) {
    if (flo==0.) return lo;
    if (fhi==0.) return hi;
    auto tolerance=boost::math::tools::eps_tolerance<double>(44);
    boost::uintmax_t count=160;
    const auto interval=boost::math::tools::toms748_solve(f,lo,hi,flo,fhi,tolerance,count);
    if (!tolerance(interval.first,interval.second)) throw std::runtime_error("EOS Riemann root did not converge");
    return 0.5*interval.first+0.5*interval.second;
}

struct wave {
    state downstream;
    double delta; // signed velocity jump in the pressure function
    double speed; // shock speed relative to the upstream gas
};

template<class EOS>
class wave_curve {
    const EOS& eos;
    static double ratio(double z) {
        const double z3=z*z*z;
        return z3*z3;
    }
    // z=(rho/rho0)^(1/6) regularizes the velocity integral at vacuum
    // for both nonrelativistic degenerate matter and a radiation gas.
    double fan_integral(double z) const {
        if (z==1.) return 0.;
        const auto integrand=[&](double t){return (6./t)*eos.isentropic(ratio(t)).sound;};
        const double half_width=0.5*(1.-z), mid=1.-half_width;
        // Near a weak wave the midpoint rule already has roundoff-level
        // relative error. For larger waves use a normalized interval so the
        // embedded rule compares both error and tolerance at the same scale.
        if (half_width<1.e-8) return -2.*half_width*integrand(mid);
        using rule=boost::math::quadrature::gauss_kronrod<double,15>;
        const auto normalized=[&](double x){return integrand(mid+half_width*x);};
        const double integral=half_width*rule::integrate(normalized,-1.,1.,12,2.e-10);
        if (!std::isfinite(integral)) throw std::domain_error("EOS isentrope has no finite rarefaction integral");
        return -integral;
    }
public:
    state upstream;
    double velocity;

    wave_curve(const EOS& model, double rho, double u, double p) : eos(model),velocity(u) {
        if (!(rho>0. && p>0. && std::isfinite(u)) || !eos.from_pressure(rho,p,upstream))
            throw std::domain_error("Exact EOS Riemann solver requires physical upstream states");
    }

    wave at(double p) const {
        if (p==upstream.p) return {upstream,0.,upstream.sound};
        if (p<upstream.p) {
            if (p==0.) return {{0.,0.,0.,0.},fan_integral(0.),0.};
            const auto f=[&](double z){return eos.isentropic(ratio(z)).p-p;};
            const double z=root(f,0.,1.,-p,upstream.p-p);
            return {eos.isentropic(ratio(z)),fan_integral(z),0.};
        }
        // Solve for relative compression 1-v*/v0. The residual is the
        // specific-energy Hugoniot multiplied by rho0. A candidate below
        // the cold curve lies past the physical downstream root.
        const double mean_pressure=0.5*p+0.5*upstream.p;
        const auto residual=[&](double compression,state& trial){
            const double volume=1.-compression;
            if (!eos.from_pressure(upstream.rho/volume,p,trial))
                return -std::numeric_limits<double>::infinity();
            const double value=volume*trial.internal-upstream.internal-mean_pressure*compression;
            if (!std::isfinite(value)) throw std::runtime_error("EOS shock energy jump is unrepresentable");
            return value;
        };
        double lo=0., hi=0.5;
        state best,trial;
        if (!eos.from_pressure(upstream.rho,p,best))
            throw std::domain_error("EOS shock energy is undefined at the trial pressure");
        if (best.internal<=upstream.internal) {
            // At a one-ulp pressure increment the energy inversion can round
            // to the upstream value. The acoustic limit avoids a zero jump.
            const double delta=(p-upstream.p)/(upstream.rho*upstream.sound);
            return {best,delta,upstream.sound};
        }
        while (residual(hi,trial)>0.) {
            lo=hi; best=trial;
            hi=0.5*(hi+1.);
            if (hi==1.) throw std::runtime_error("EOS shock compression is unrepresentable");
        }
        // Keep the EOS-admissible end of the bracket, including a pure-cold shock.
        for (int i=0; i<110; ++i) {
            const double mid=0.5*(lo+hi);
            if (mid==lo || mid==hi) break;
            if (residual(mid,trial)>0.) {lo=mid; best=trial;}
            else hi=mid;
        }
        if (lo==0.) return {upstream,(p-upstream.p)/(upstream.rho*upstream.sound),upstream.sound};
        const double speed=std::sqrt(((p-upstream.p)/upstream.rho)/lo);
        return {best,lo*speed,speed};
    }

    eos_sample fan(bool left,double xi=0.) const {
        const double sign=left ? 1. : -1.;
        const auto sonic=[&](double z) {
            return sign*(velocity-xi)-fan_integral(z)-eos.isentropic(ratio(z)).sound;
        };
        const double z=root(sonic,0.,1.,sonic(0.),sign*(velocity-xi)-upstream.sound);
        const auto s=eos.isentropic(ratio(z));
        return {s.rho,xi+sign*s.sound,s.p,left,s.internal};
    }
};

// Solve the contact pressure once. The EOS models must outlive this object.
// Sample in the same frame as the given velocities, at any xi=(x-x0)/t.
template<class EOS>
class riemann_solution {
    wave_curve<EOS> l,r;
    wave wl,wr;
    std::array<double,5> edges;
    bool vacuum=false;
public:
    riemann_solution(double rho_l,double ul,double pl,const EOS& eos_l,
        double rho_r,double ur,double pr,const EOS& eos_r)
      : l(eos_l,rho_l,ul,pl),r(eos_r,rho_r,ur,pr) {
        double p=pl;
        if (pl!=pr || ul!=ur) {
            const auto residual=[&](double trial){
                const double value=(ur-ul)+l.at(trial).delta+r.at(trial).delta;
                if (!std::isfinite(value)) throw std::runtime_error("EOS Riemann velocity jump is unrepresentable");
                return value;
            };
            double lo=std::min(pl,pr), hi=std::max(pl,pr);
            double flo=residual(lo), fhi=hi==lo ? flo : residual(hi);
            if (flo>0.) {
                // A mild double rarefaction brackets above p_min/2. Reserve
                // integration of both fans to vacuum for stronger expansions.
                hi=lo; fhi=flo;
                lo=0.5*hi; flo=residual(lo);
                if (flo>0.) {
                    const double ltail=ul-l.at(0.).delta,rtail=ur+r.at(0.).delta;
                    if (ltail<=rtail) {
                        vacuum=true;
                        edges={ul-l.upstream.sound,ltail,0.5*ltail+0.5*rtail,rtail,ur+r.upstream.sound};
                        return;
                    }
                    double ratio=0.25;
                    do {
                        hi=lo; fhi=flo; lo=hi*ratio;
                        if (lo==0.) throw std::runtime_error("EOS Riemann star pressure underflow");
                        flo=residual(lo);
                        ratio=std::max(ratio*ratio,1.e-80);
                    } while (flo>0.);
                }
            } else if (fhi<0.) {
                do {
                    lo=hi; flo=fhi; hi*=2.;
                    if (!std::isfinite(hi)) throw std::runtime_error("EOS Riemann star pressure overflow");
                    fhi=residual(hi);
                } while (fhi<0.);
            }
            p=root(residual,lo,hi,flo,fhi);
        }
        wl=l.at(p); wr=r.at(p);
        const double contact=std::abs(ul)+std::abs(wl.delta)<=std::abs(ur)+std::abs(wr.delta)
            ? ul-wl.delta : ur+wr.delta;
        edges={ul-l.upstream.sound,contact-wl.downstream.sound,contact,
            contact+wr.downstream.sound,ur+r.upstream.sound};
        if (p>pl) edges[0]=edges[1]=ul-wl.speed;
        if (p>pr) edges[4]=edges[3]=ur+wr.speed;
    }

    // Left head/tail, contact, right tail/head. Both shock edges coincide.
    const std::array<double,5>& speeds() const {return edges;}

    eos_sample sample(double xi) const {
        const auto result=[](const state& s,double u,bool left) {
            return eos_sample{s.rho,u,s.p,left,s.internal};
        };
        if (xi<=edges[0]) return result(l.upstream,l.velocity,true);
        if (xi<edges[1]) return l.fan(true,xi);
        if (xi>=edges[4]) return result(r.upstream,r.velocity,false);
        if (xi>edges[3]) return r.fan(false,xi);
        if (vacuum) return {0.,0.,0.,true,0.};
        const bool left=xi<=edges[2];
        return result(left ? wl.downstream:wr.downstream,edges[2],left);
    }
};

} // namespace exact_eos_detail

// One-dimensional exact solution for a convex EOS, sampled in the face frame.
// Species stay with their donor throughout each elementary wave.
template<class EOS>
eos_sample sample_exact_eos(double rho_l,double ul,double pl,const EOS& eos_l,
    double rho_r,double ur,double pr,const EOS& eos_r) {
    return exact_eos_detail::riemann_solution<EOS>(
        rho_l,ul,pl,eos_l,rho_r,ur,pr,eos_r).sample(0.);
}

template<class Phys,class State>
eos_sample sample_exact_nonideal(double rho_l,double ul,double pl,const State& conserved_l,
    double rho_r,double ur,double pr,const State& conserved_r) {
    using model=exact_eos_detail::adiabat<Phys>;
    const model l(rho_l,pl,unitiger_eos::gas_coefficient<Phys>(conserved_l,conserved_l.size()));
    const model r(rho_r,pr,unitiger_eos::gas_coefficient<Phys>(conserved_r,conserved_r.size()));
    return sample_exact_eos(rho_l,ul,pl,l,rho_r,ur,pr,r);
}

} // namespace unitiger_riemann

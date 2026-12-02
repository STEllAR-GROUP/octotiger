// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/riemann_exact.hpp"
#include "octotiger/unitiger/riemann_exact_eos.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>

namespace {
struct physics {
    static inline double A_, B_=1., IPR_IC_=1., IPR_RC_, fgamma_=1.4;
    static constexpr double IPR_NR_tol=1.e-14;
    static constexpr int IPR_NR_maxiter=70,spc_i=0;
    static constexpr std::array<double,2> mu_={1.,4.};
};
using sample=unitiger_riemann::eos_sample;

void check(const char* name,double value,double expected,double rel=3.e-8) {
    if (!(std::abs(value-expected)<=rel*std::max(1.e-12,std::abs(expected)))) {
        std::fprintf(stderr,"%s: %.17g, expected %.17g\n",name,value,expected);
        std::exit(EXIT_FAILURE);
    }
}

sample solve(double rl,double ul,double pl,double rr,double ur,double pr,double x_l=1.,double x_r=1.) {
    const std::array<double,2> l={rl*x_l,rl*(1.-x_l)},r={rr*x_r,rr*(1.-x_r)};
    return unitiger_riemann::sample_exact_nonideal<physics>(rl,ul,pl,l,rr,ur,pr,r);
}

void ideal_limit() {
    // A weak fan should cost one embedded quadrature rule. Integrating on a
    // shrinking unscaled interval previously exhausted the recursion depth.
    using model=unitiger_riemann::exact_eos_detail::adiabat<physics>;
    struct counted_model : model {
        using model::model;
        mutable int calls=0;
        unitiger_riemann::exact_eos_detail::state isentropic(double ratio) const {
            ++calls;
            return model::isentropic(ratio);
        }
    } counted(1.,1.,0.);
    const unitiger_riemann::exact_eos_detail::wave_curve<counted_model> weak(counted,1.,0.,1.);
    const auto w=weak.at(1.-1.e-6);
    check("weak fan velocity",w.delta,2.*std::sqrt(physics::fgamma_)/(physics::fgamma_-1.)
        *std::expm1((physics::fgamma_-1.)/(2.*physics::fgamma_)*std::log1p(-1.e-6)),2.e-8);
    if (counted.calls>100) {std::fprintf(stderr,"Weak fan evaluated EOS %d times\n",counted.calls); std::exit(EXIT_FAILURE);}
    // Sweeping the frame through each problem samples shocks, both donors,
    // both fan interiors and vacuum. The analytic sampler is independent.
    for (const std::array<double,6> problem:{
            std::array<double,6>{1.,0.,1.,0.125,0.,0.1},
            {0.125,0.,0.1,1.,0.,1.},{1.,-2.,1.,0.9,2.,0.8},
            {1.,5.,1.,0.1,-3.,0.5},{1.,-10.,1.,1.,10.,1.}}) {
        const auto [rl,ul,pl,rr,ur,pr]=problem;
        for (int i=-32;i<=32;++i) {
            const double frame=i*0.37;
            const auto expected=unitiger_riemann::sample_exact(rl,ul-frame,pl,rr,ur-frame,pr,physics::fgamma_);
            const auto s=solve(rl,ul-frame,pl,rr,ur-frame,pr);
            check("ideal-limit density",s.rho,expected.rho);
            check("ideal-limit pressure",s.pressure,expected.pressure);
            check("ideal-limit velocity",s.velocity,expected.velocity);
            check("ideal-limit energy",s.internal,expected.pressure/(physics::fgamma_-1.));
        }
    }
}

// Independent reference integrals on a finite positive-density interval.
template<class F> double integral(F f,double a,double b) {
    constexpr int n=500;
    const double h=(b-a)/n;
    double sum=f(a)+f(b);
    for (int k=1;k<n;++k) sum+=(2.+2.*(k%2))*f(a+k*h);
    return h*sum/3.;
}

void white_dwarf() {
    physics::A_=0.2; physics::fgamma_=5./3.;
    const double gm1=physics::fgamma_-1.;
    const auto cold0=unitiger_eos::cold_curve<physics>(1.);
    for (const double thermal:{0.,0.25}) {
        const double p0=cold0.p+thermal, e0=cold0.e+thermal/gm1;
        // Prescribe a density jump, then solve the linear-in-p WD Hugoniot.
        const double rho=2.1,v=1./rho;
        const auto cold=unitiger_eos::cold_curve<physics>(rho);
        const double p=(e0-(cold.e-cold.p/gm1)*v-0.5*p0*(v-1.))
            /(v/gm1+0.5*(v-1.));
        const double u=std::sqrt((p-p0)*(1.-v));
        auto s=solve(1.,u,p0,1.,-u,p0);
        check("WD shock density",s.rho,rho);
        check("WD shock pressure",s.pressure,p);
        check("WD shock energy",s.internal,cold.e+(p-cold.p)/gm1);
        const double rare_rho=0.35;
        const auto rare=unitiger_eos::cold_curve<physics>(rare_rho);
        const auto c=[&](double r){
            return std::sqrt(unitiger_eos::cold_curve<physics>(r).dpdr
                +physics::fgamma_*thermal*std::pow(r,gm1));
        };
        const double jump=integral([&](double r){return c(r)/r;},rare_rho,1.);
        s=solve(1.,-jump,p0,1.,jump,p0);
        check("WD rarefaction density",s.rho,rare_rho);
        check("WD rarefaction pressure",s.pressure,rare.p+thermal*std::pow(rare_rho,physics::fgamma_));
        // Move the face to the sonic point inside the left rarefaction.
        const double fan_rho=0.67;
        const double face=-jump+integral([&](double r){return c(r)/r;},fan_rho,1.)-c(fan_rho);
        s=solve(1.,-jump-face,p0,1.,jump-face,p0);
        check("WD sonic density",s.rho,fan_rho);
        check("WD sonic velocity",s.velocity,c(fan_rho));
    }
    physics::A_=0.;
}

void ipr() {
    // With gamma=4/3 both components obey p=u/3 even across a chemical
    // discontinuity. This is an independent exact reference while exercising
    // the IPR EOS itself at each pressure root and quadrature point.
    physics::fgamma_=4./3.;
    for (const double radiation:{1.e-8,1.,1.e8}) {
        physics::IPR_RC_=radiation;
        for (const double frame:{-1.5,-0.8,-0.3,0.,0.7,1.5}) {
            const auto s=solve(1.,-frame,1.,0.125,-frame,0.1,0.1,0.9);
            const auto ideal=unitiger_riemann::sample_exact(1.,-frame,1.,0.125,-frame,0.1,4./3.);
            check("IPR gamma=4/3 density",s.rho,ideal.rho);
            check("IPR gamma=4/3 velocity",s.velocity,ideal.velocity);
            check("IPR gamma=4/3 pressure",s.pressure,ideal.pressure);
            check("IPR gamma=4/3 energy",s.internal,3.*ideal.pressure);
        }
    }
    physics::IPR_RC_=0.7; physics::fgamma_=5./3.;
    const double gm1=physics::fgamma_-1.,a=physics::IPR_RC_;
    // X=(0.4,0.6) and mu_s=(1,4).
    const double k=0.4+0.6/4., t0=0.8,p0=k*t0+a*std::pow(t0,4)/3.;
    const double e0=k*t0/gm1+a*std::pow(t0,4), rho=2.1,v=1./rho;
    const auto pressure=[&](double r,double t){return r*k*t+a*std::pow(t,4)/3.;};
    const auto energy=[&](double r,double t){return r*k*t/gm1+a*std::pow(t,4);};
    double lo=t0, hi=10.;
    for (int i=0;i<100;++i) {
        const double t=0.5*(lo+hi);
        if (energy(rho,t)*v-e0+0.5*(pressure(rho,t)+p0)*(v-1.)>0.) hi=t;
        else lo=t;
    }
    const double p=pressure(rho,hi),u=std::sqrt((p-p0)*(1.-v));
    auto s=solve(1.,u,p0,1.,-u,p0,0.4,0.4);
    check("IPR shock density",s.rho,rho);
    check("IPR shock pressure",s.pressure,p);
    check("IPR shock energy",s.internal,energy(rho,hi));

    // Reference adiabat by direct bisection on the specific entropy in T.
    const auto entropy=[&](double r,double t) {
        return (k/gm1)*std::log(t)-k*std::log(r)+(4./3.)*a*t*t*t/r;
    };
    const double entropy0=entropy(1.,t0);
    const auto temperature=[&](double r){
        double lo=0.,hi=t0;
        for (int j=0;j<80;++j) {
            const double t=0.5*(lo+hi);
            if (entropy(r,t)>entropy0) hi=t;
            else lo=t;
        }
        return hi;
    };
    const double rare_rho=0.38;
    const auto c=[&](double r) {
        const double t=temperature(r), gas=r*k*t, rad=a*std::pow(t,4)/3.;
        return std::sqrt((gas+std::pow(gas+4.*rad,2)/(gas/gm1+12.*rad))/r);
    };
    const double jump=integral([&](double r){return c(r)/r;},rare_rho,1.);
    s=solve(1.,-jump,p0,1.,jump,p0,0.4,0.4);
    check("IPR rarefaction density",s.rho,rare_rho);
    check("IPR rarefaction pressure",s.pressure,pressure(rare_rho,temperature(rare_rho)));
    s=solve(1.,-10.,p0,1.,10.,p0,0.4,0.4);
    check("IPR vacuum",s.rho,0.);

    // Equal-pressure composition jump: rightward/leftward motion must
    // return the appropriate donor's material energy at the same pressure.
    for (const double vel:{-0.1,0.1}) {
        s=solve(1.,vel,p0,2.,vel,p0,0.4,1.);
        const double sampled_rho=vel<0.?2.:1., sampled_k=vel<0.?1.:k;
        lo=0.; hi=10.;
        for (int j=0;j<80;++j) {
            const double t=0.5*(lo+hi);
            if (sampled_k*sampled_rho*t+a*std::pow(t,4)/3.>p0) hi=t;
            else lo=t;
        }
        check("IPR composition donor",s.rho,sampled_rho);
        check("IPR composition energy",s.internal,sampled_rho*sampled_k*hi/gm1+a*std::pow(hi,4));
    }
}
}

int main() {
    ideal_limit();
    white_dwarf();
    ipr();
    std::puts("Exact general-EOS Riemann regressions passed");
}

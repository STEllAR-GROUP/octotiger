// Distributed under the Boost Software License, Version 1.0.
#include "bench.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace bench {
double physics::fgamma_=1.4, physics::de_switch_1=.001, physics::A_=0., physics::B_=1.;
double physics::IPR_IC_=0., physics::IPR_RC_=0., physics::IPR_NR_tol=1.e-14, physics::IPR_eint_floor=0.;
int physics::IPR_NR_maxiter=50;
double physics::mu_[5]={1.,1.15,1.28,1.41,1.63};

std::vector<block> inputs(int batch) {
    std::vector<block> blocks;
    blocks.reserve(2*batch);
    for (int group=0; group<2; ++group) {
        for (int s=0; s<batch; ++s) {
            block b{fields(nf),fields(3),group ? .41 : .13};
            for (auto& f:b.u) f.reserve(cells);
            for (auto& f:b.x) f.reserve(cells);
            for (int i=0;i<pitch;++i) for (int j=0;j<pitch;++j) for (int k=0;k<pitch;++k) {
                // Distinct offsets and waves give each CFL maximum a unique face.
                const double x=(i-bw+.5)/n-.45+.017*s;
                const double y=(j-bw+.5)/n-.49-.011*s;
                const double z=(k-bw+.5)/n-.46+.013*s;
                const double phase=1.71*x+2.39*y-.83*z+.23*s;
                const bool high=x-.73*y+.24*z>.035+.004*s;
                const double rho=(group ? (high ? 1. : .125) : 1.)*(1.+.11*std::sin(phase));
                const double p=(group ? (high ? 1. : .1) : 1.)*(1.+.09*std::cos(.71*phase-.13*z));
                const double v[]={.27+.22*std::sin(phase)+.09*x, -.11+.12*std::cos(phase)-.17*y,
                    .06-.21*z+.08*std::sin(.59*phase)};
                const double thermal=p/(physics::fgamma_-1.);
                const double fractions[]={.10+.015*std::sin(phase),.16,.21,.24,.29-.015*std::sin(phase)};
                b.x[0].push_back(x); b.x[1].push_back(y); b.x[2].push_back(z);
                b.u[0].push_back(rho);
                b.u[1].push_back(thermal+.5*rho*(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]));
                b.u[2].push_back(std::pow(thermal,1./physics::fgamma_));
                b.u[3].push_back(rho*(.25*x-.13*y+.04*z));
                for (int d=0;d<3;++d) b.u[4+d].push_back(rho*v[d]);
                b.u[7].push_back(rho*(y*v[2]-z*v[1]));
                b.u[8].push_back(rho*(z*v[0]-x*v[2]));
                b.u[9].push_back(rho*(x*v[1]-y*v[0]));
                for (int f=0;f<5;++f) {
                    const double fraction=group ? (f==int(high) ? .8 : f==4 ? .2 : 0.) : fractions[f];
                    b.u[10+f].push_back(rho*fraction);
                }
            }
            blocks.push_back(std::move(b));
        }
    }
    return blocks;
}

void compare(const char* backend,int variant,int batch,const output& expected,const output& actual) {
    double maximum=0.;
    for (int b=0;b<2*batch;++b) {
        for (int i=0;i<result_size;++i) {
            const double ref=expected.at(b)[i], value=actual.at(b)[i];
            const double err=std::abs(value-ref)/std::max(1.,std::abs(ref));
            if (!std::isfinite(err) || err>3.e-12) {
                std::fprintf(stderr,"reference=%.17g candidate=%.17g scaled_error=%.9g\n",ref,value,err);
                throw std::runtime_error(std::string(backend)+" variant "+std::to_string(variant)+
                    " differs at block "+std::to_string(b)+", output "+std::to_string(i)+
                    " (fluxes followed by CFL speed, dimension, xyz, left/right states)");
            }
            maximum=std::max(maximum,err);
        }
    }
    std::printf("verify,%s,%d,%d,%d,%.17g\n",backend,variant,batch,2*batch*result_size,maximum);
}
} // namespace bench

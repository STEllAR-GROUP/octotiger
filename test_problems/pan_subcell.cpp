// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/pan_dg_octree_rhs.hpp"
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#ifdef OCTOTIGER_HAVE_PAN_CUDA
#include <cuda_runtime_api.h>
#endif

using namespace octotiger::pan_dg;
namespace {
void cold_atmosphere(bool cuda) {
    constexpr int n=2,cells=n*n*n,span=modes*cells;
    constexpr double rho=1e-10, p=1.267490374e-19,gamma=5./3.;
    constexpr double phi0=0.25, gradient[]={0.4,-0.2,0.1};
    std::array<double,fields*span> u{}, euler, grav;
    std::array<double,span> phi{}, mass;
    std::array<double,3*span> g{}, zero{};
    for (int c=0;c<cells;++c) {
        u[c]=rho;
        u[4*span+c]=(c<n*n ? p : 2*p)/(gamma-1);
        phi[c]=phi0;
        for (int d=0;d<3;++d) g[d*span+c]=gradient[d];
    }
    auto evaluate=octree_rhs_simd;
#ifdef OCTOTIGER_HAVE_PAN_CUDA
    if (cuda) evaluate=octree_rhs_cuda;
#endif
    for (auto rule:{node_rule::legendre,node_rule::lobatto}) for (int mask=0;mask<3;++mask) {
        subcell_layout layout;
        layout.index.assign(cells,-1);
        for (int c=0;c<cells;++c) if (mask==2 || (mask==1 && c<n*n)) {
            layout.index[c]=int(layout.selected.size());layout.selected.push_back(c);
        }
        const int count=int(layout.selected.size());
        std::vector<double> sub(count*fields*343),sub_euler(sub.size()),sub_grav(sub.size());
        octree_rhs_input v{};
        v.n=n;v.dx=1;v.gamma=gamma;v.four_pi_G=1;v.nodes=rule;v.periodic=true;
        v.gas=u.data();v.energy=u.data()+4*span;v.has_reference=false;
        if (count) {
            subcell_initialize(v.gas,v.energy,cells,layout,gamma,sub.data());
            v.fv={layout.index.data(),layout.selected.data(),count,sub.data(),nullptr,sub_euler.data()};
        }
        v.euler_only=true;
        evaluate(v,euler.data(),nullptr);
        v.euler_only=false;v.phi=v.g=zero.data();
        if (count) v.fv.rhs=sub_grav.data();
        evaluate(v,mass.data(),nullptr);
        // At zero gravity every residual, including the cold-pressure HLLC
        // wave, must coincide with Euler down to the precision of that field.
        v.phi=v.g=v.phi_dot=v.g_dot=zero.data();
        evaluate(v,grav.data(),nullptr);
        double error=0,signal=0;
        for (int f=0;f<fields;++f) {
            double norm=0,delta=0;
            auto sample=[&](double got,double expected) {
                if (!std::isfinite(got)) throw std::runtime_error("nonfinite no-reference cold flux");
                norm=std::max(norm,std::abs(expected));
                delta=std::max(delta,std::abs(got-expected));
            };
            for (int i=0;i<span;++i) {
                sample(grav[f*span+i],euler[f*span+i]);
                if (!f) sample(mass[i],euler[i]);
            }
            for (int k=0;k<count;++k) for (int i=0;i<343;++i) {
                const int a=(k*fields+f)*343+i;
                sample(sub_grav[a],sub_euler[a]);
            }
            error=std::max(error,delta/std::max(1.e-100,norm));
            if (!f) signal=norm;
        }
        if (!(signal>1e-15 && error<1e-12)) throw std::runtime_error("cold no-reference flux differs from Euler");
        // A constant potential transports phi times the mass flux. A
        // constant gradient produces -rho*grad(phi) in the momentum means.
        v.phi=phi.data();v.g=g.data();
        evaluate(v,grav.data(),nullptr);
        auto check=[&](double value,double expected,double scale) {
            if (!std::isfinite(value) || std::abs(value-expected)>2e-12*scale)
                throw std::runtime_error("incorrect no-reference gravity momentum or total energy");
        };
        for (int c=0;c<cells;++c) for (int m=0;m<modes;++m) {
            const int i=m*cells+c;
            for (int d=0;d<3;++d) check(grav[(1+d)*span+i],euler[(1+d)*span+i]-(m==0 ? rho*gradient[d] : 0),rho);
            check(grav[4*span+i],euler[4*span+i]+phi0*euler[i],signal);
        }
        for (int k=0;k<count;++k) for (int i=0;i<343;++i) {
            const int a=k*fields*343+i;
            for (int d=0;d<3;++d) check(sub_grav[a+(1+d)*343],sub_euler[a+(1+d)*343]-rho*gradient[d],rho);
            check(sub_grav[a+4*343],sub_euler[a+4*343]+phi0*sub_euler[a],signal);
        }
        std::printf("cold no-reference mask %d, mass signal %.3e, Euler relative error %.3e\n",mask,signal,error);
    }
}
void test(bool cuda) {
    std::array<double,fields*modes> mode{};
    std::array<double,343> sub;
    double roundtrip=0;
    for (int m=0;m<modes;++m) {
        mode.fill(0);mode[m]=1;
        subcell_project(mode.data(),1,sub.data());
        std::array<double,modes> out;
        subcell_reconstruct(sub.data(),out.data(),1);
        for (int j=0;j<modes;++j) roundtrip=std::max(roundtrip,std::abs(out[j]-mode[j]));
    }
    if (roundtrip>5e-14) throw std::runtime_error("Pan subcell P3 reconstruction lost a polynomial");
    mode.fill(0);mode[0]=1;mode[4*modes]=1.5;
    subcell_layout layout;
    layout.choose(mode.data(),mode.data()+4*modes,nullptr,nullptr,1,5./3,false);
    if (!layout.selected.empty()) throw std::runtime_error("FV detector flagged a constant");
    mode[10]=0.7; // positive but containing excessive P3 momentum-free density power
    layout.choose(mode.data(),mode.data()+4*modes,nullptr,nullptr,1,5./3,false);
    if (layout.selected.size()!=1) throw std::runtime_error("FV detector missed a troubled polynomial");
    layout.choose(mode.data(),mode.data()+4*modes,mode.data(),mode.data()+4*modes,1,5./3,false);
    if (!layout.selected.empty()) throw std::runtime_error("FV detector damped an admissible reference");
    mode[10]=2.8;
    layout.choose(mode.data(),mode.data()+4*modes,mode.data(),mode.data()+4*modes,1,5./3,false);
    if (layout.selected.size()!=1) throw std::runtime_error("FV detector missed a negative subcell average");
    if (layout.reference_scale.size()!=1 || !(layout.reference_scale[0]>0 && layout.reference_scale[0]<1))
        throw std::runtime_error("FV reference positivity did not follow the selected state");
    std::array<double,fields*343> state,rhs;
    if (!subcell_initialize(mode.data(),mode.data()+4*modes,1,layout,5./3,state.data()))
        throw std::runtime_error("FV positivity did not rescale");
    double mean=0;
    for (int s=0;s<343;++s) {if (!(state[s]>0)) throw std::runtime_error("Negative subcell density");mean+=state[s]/343;}
    if (std::abs(mean-1)>1.e-13) throw std::runtime_error("FV positivity changed the mean");

    // Independently retained substates can become inadmissible even when
    // their reconstructed P3 field and all conserved cell means are positive.
    state.fill(0);
    for (int s=0;s<343;++s) {state[s]=1;state[343+s]=0.1;state[1372+s]=6;}
    state[0]=-0.1;
    const double before_rho=subcell_mean(state.data());
    if (!(subcell_limit_density(state.data())<1 && state[0]>0) ||
            std::abs(subcell_mean(state.data())-before_rho)>2e-14)
        throw std::runtime_error("FV density repair changed its mean");
    std::array<double,343> thermal;
    for (int s=0;s<343;++s) thermal[s]=state[1372+s]-5;
    thermal[1]=-1;state[1373]=4;
    const double before_total=subcell_mean(state.data()+1372), before_gas=subcell_mean(thermal.data());
    if (!(subcell_limit_thermal(state.data(),thermal.data(),5./3)<1))
        throw std::runtime_error("FV thermal repair did not trigger");
    for (int s=0;s<343;++s) {
        const double cell[]={state[s],state[343+s],state[686+s],state[1029+s],thermal[s]};
        if (!admissible_mean(cell,5./3) || std::abs(state[1372+s]-thermal[s]-5)>2e-14)
            throw std::runtime_error("FV thermal correction failed");
    }
    if (std::abs(before_gas-subcell_mean(thermal.data()))>2e-14 ||
            std::abs(before_total-subcell_mean(state.data()+1372))>2e-14)
        throw std::runtime_error("FV thermal repair changed its energy means");

    // The compact solution can contain subcell differences that no P3
    // polynomial represents. On a contact wave HLLC must transport these
    // actual retained means exactly like first-order upwind finite volumes.
    const double speed=.25;
    for (int s=0;s<343;++s) {
        const double rho=1+0.2*std::sin(2.8*(s/49));
        state[s]=rho;state[343+s]=rho*speed;state[686+s]=state[1029+s]=0;
        state[1372+s]=1.5+0.5*rho*speed*speed;
    }
    subcell_restore(layout,state.data(),mode.data(),1);
    std::array<double,fields*modes> modal_rhs;
    octree_rhs_input v{};
    v.n=1;v.dx=1;v.gamma=5./3;v.euler_only=true;v.periodic=true;
    v.gas=mode.data();v.energy=mode.data()+4*modes;
    v.fv={layout.index.data(),layout.selected.data(),1,state.data(),nullptr,rhs.data()};
    if (cuda) {
#ifdef OCTOTIGER_HAVE_PAN_CUDA
        octree_rhs_cuda(v,modal_rhs.data(),nullptr);
#endif
    } else octree_rhs_simd(v,modal_rhs.data(),nullptr);
    double error=0;
    for (int s=0;s<343;++s) {
        const double adv=-7*speed*(state[s]-state[(s+294)%343]);
        const double expected[]={adv,speed*adv,0,0,0.5*speed*speed*adv};
        for (int f=0;f<fields;++f) error=std::max(error,std::abs(rhs[f*343+s]-expected[f]));
    }
    if (error>3e-13 || std::abs(modal_rhs[0])>1e-14) throw std::runtime_error("FV subcell contact transport failed");
    std::printf("P3 round-trip %.3e; 343-cell HLLC contact %.3e\n",roundtrip,error);
}
}
int main(int argc,char** argv) {
    const bool cuda=argc==2 && std::string(argv[1])=="--cuda";
#ifdef OCTOTIGER_HAVE_PAN_CUDA
    int devices=0;
    if (cuda && (cudaGetDeviceCount(&devices)!=cudaSuccess || !devices)) return 77;
#else
    if (cuda) return 77;
#endif
    try {test(cuda);cold_atmosphere(cuda);} catch (const std::exception& e) {std::fprintf(stderr,"%s\n",e.what());return 1;}
}

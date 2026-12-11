// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/pan_dg.hpp"
#include "octotiger/unitiger/pan_dg_cuda.hpp"
#include "octotiger/unitiger/pan_dg_gravity.hpp"
#include "octotiger/unitiger/pan_dg_poisson.hpp"
#include "octotiger/unitiger/pan_periodic_fv.hpp"
#include "octotiger/unitiger/pan_nodes.hpp"
#include "octotiger/gravity/pan_projection.hpp"
#ifdef OCTOTIGER_HAVE_CUDA
#include <cuda_runtime_api.h>
#endif
#include <cstdio>
#include <string_view>
using namespace octotiger::pan_dg;

namespace {
constexpr int n=3,cells=n*n*n,count=cells*fields*modes;
constexpr double dx=2./n,gamma_gas=1.4,t_end=.03;
void initial(double* u) {
    std::fill_n(u,count,0.);
    for (int c=0;c<cells;++c) for (int i=0;i<nq;++i)
        for (int j=0;j<nq;++j) for (int k=0;k<nq;++k) {
            double pt[fields];
            wave_state(-1+dx*(c/n/n+(1+node(i))/2),-1+dx*(c/n%n+(1+node(j))/2),
                -1+dx*(c%n+(1+node(k))/2),0,gamma_gas,pt);
            const double w=weight(i)*weight(j)*weight(k)/8;
            for (int m=0;m<modes;++m) {
                const double moment=w*inv_mass(m)*basis(m,node(i),node(j),node(k));
                for (int f=0;f<fields;++f) u[(f*modes+m)*cells+c]+=pt[f]*moment;
            }
        }
}
void check(bool ok,const char* error) { if (!ok) throw std::runtime_error(error); }
// A stationary, positive sharp subcell profile has an oscillatory P3 lift.
// Retaining the subcells and releasing an admissible modal readout are
// separate requirements. Drive the profile exactly in step one, retain it
// through step two, then release the cell to DG in step three.
void sharp_fv_readout() {
    constexpr int span=fields*modes;
    auto u=allocate_field(span);
    std::fill_n(u.get(),span,0.);
    u[0]=1;u[4*modes]=1;
    int step=0;
    bool clipped=false,retained=false,released=false;
    auto choose=[&](const double*,const double*) {
        ++step;
        subcell_layout layout;
        layout.index={step<3 ? 0 : -1};
        if (step<3) layout.selected={0};
        return layout;
    };
    auto positive=[&](double* stage,double* sub,const int* selected,int) {
        for (int f=0;f<fields;++f) restore_fv_field{selected,sub,stage,1}(f);
        clipped|=limit_positive_cell(stage,1,gamma_gas,nullptr,node_rule::lobatto)<1.;
    };
    auto spatial=[&](const double* state,double* rhs,double,const subcell_view& fv) {
        std::fill_n(rhs,span,0.);
        if (!fv.count) {
            for (int k=0;k<4;++k) {
                double rho=0,energy=0;
                for (int m=0;m<modes;++m) {
                    const double b=basis(m,node(k,node_rule::lobatto),0.,0.);
                    rho+=state[m]*b;energy+=state[4*modes+m]*b;
                }
                check(rho>0 && energy>0,"negative released FV polynomial");
            }
            released=true;
            return;
        }
        for (int f=0;f<fields;++f) for (int c=0;c<subcells_per_cell;++c) {
            const double value=f==0 || f==4 ? (c/49<3 ? .001 : 1.999) : 0.;
            const int i=f*subcells_per_cell+c;
            fv.rhs[i]=step==1 && (f==0 || f==4) ? value-1. : 0.;
            if (step==2) {
                check(std::abs(fv.conserved[i]-value)<2.e-15,"FV readout changed raw subcells");
                retained=true;
            }
        }
        for (int f=0;f<fields;++f) subcell_reconstruct(fv.rhs+f*subcells_per_cell,rhs+f*modes,1);
    };
    auto map=[](std::size_t size,auto op){for (std::size_t i=0;i<size;++i) op(i);};
    auto copy=[](double* target,const double* source,std::size_t size){std::copy_n(source,size,target);};
    periodic_fv_steps(u.get(),1,gamma_gas,1.,3,time_integrator::ssprk3,allocate_field,map,copy,
        [](const double* state){return state+4*modes;},choose,host_fv_indices,spatial,
        [](double*,double*,bool){},positive);
    check(clipped && retained && released,"unexercised FV positivity or transition");
    check(std::abs(u[0]-(3*.001+4*1.999)/7)<1.e-14,"FV positivity changed cell mean");
}
// Independently reintegrate rho*phi/2 on the modal basis. The gas and
// binding terms exchange between cells in the moving periodic problem.
double physical_energy(const double* u,double coupling) {
    constexpr auto length=modes*cells;
    auto source=allocate_field(length),phi=allocate_field(length);
    double mean=0;
    for (int i=0;i<cells;++i) mean+=u[i]/cells;
    for (int i=0;i<length;++i) source[i]=coupling*u[i];
    periodic_poisson(n,dx).solve(source.get(),phi.get());
    long double total=0;
    for (int c=0;c<cells;++c) {
        total+=u[4*length+c];
        for (int m=0;m<modes;++m) {
            const int i=m*cells+c;
            total+=.5*(u[i]-(m==0 ? mean : 0))*phi[i]/inv_mass(m);
        }
    }
    return double(total*dx*dx*dx);
}
void gravity_options(bool cuda,evolution_options opts) {
    constexpr int length=cells*modes;
    constexpr double G=4;
    auto u=allocate_field(count),begin=allocate_field(count),rho=allocate_field(length),p=allocate_field(length);
    for (bool stationary:{true,false}) {
        std::fill_n(u.get(),count,0.);std::fill_n(rho.get(),length,0.);std::fill_n(p.get(),length,0.);
        for (int c=0;c<cells;++c) {
            const double variation=.1*std::cos(2*wave_pi*(c/n/n+.5)/n);
            u[c]=1+variation;
            rho[c]=stationary ? u[c] : 1;
            p[c]=stationary ? .7*rho[c]*rho[c] : .7;
            u[4*length+c]=(stationary ? p[c] : .7+.15*variation)/(gamma_gas-1);
            if (!stationary) u[length+c]=variation;
        }
        std::copy_n(u.get(),count,begin.get());
        const double before=physical_energy(u.get(),G);
        double reported=0;
#ifdef OCTOTIGER_HAVE_CUDA
        if (cuda) advance_gravity_cuda(u.get(),rho.get(),p.get(),n,dx,gamma_gas,G,.0005,2,&reported,opts);
        else
#endif
        advance_gravity_simd(u.get(),rho.get(),p.get(),n,dx,gamma_gas,G,.0005,2,1,&reported,opts);
        const double after=physical_energy(u.get(),G);
        check(std::abs(after-before)<3.e-12*std::abs(before),"physical gas plus gravity energy changed");
        check(std::abs(after-reported)<3.e-12*std::abs(before),"incorrect reported gas plus gravity energy");
        double drift=0,mass=0;
        for (int c=0;c<cells;++c) mass+=u[c]-begin[c];
        for (int i=0;i<count;++i) {
            check(std::isfinite(u[i]),"nonfinite periodic gravity coefficient");
            drift=std::max(drift,std::abs(u[i]-begin[i]));
        }
        check(std::abs(mass)<1.e-13*cells,"gravity mass drift");
        check(stationary ? drift<5.e-11 : drift>1.e-6,"hydrostatic balance or nonstationary evolution failed");
        std::printf("%s %s %s %s %s coefficient change %.3g total energy error %.3g\n",
            integrator_names[int(opts.integrator)],node_names[int(opts.nodes)],limiter_names[int(opts.limiter)],
            fallback_names[int(opts.fallback)],stationary ? "hydrostatic":"moving",drift,after-before);
    }
}
void run(bool cuda,time_integrator method,node_rule nodes) {
    evolution_options opts;
    opts.integrator=method;opts.nodes=nodes;opts.limiter=modal_limiter::none;
    auto u=allocate_field(count),coarse=allocate_field(count),medium=allocate_field(count);
    auto evolve=[&](double* out,int steps) {
        initial(out);
#ifdef OCTOTIGER_HAVE_CUDA
        if (cuda) {advance_cuda(out,n,dx,gamma_gas,t_end/steps,steps,false,opts);return;}
#endif
        advance_simd(out,n,dx,gamma_gas,t_end/steps,steps,1,false,opts);
    };
    evolve(coarse.get(),2);evolve(medium.get(),4);evolve(u.get(),8);
    double a=0,b=0;
    for (int i=0;i<count;++i) {
        a=std::max(a,std::abs(coarse[i]-medium[i]));
        b=std::max(b,std::abs(medium[i]-u[i]));
    }
    const double order=std::log2(a/b);
    std::printf("%s %s temporal order %.4f differences %.4g %.4g\n",
        integrator_names[int(method)],node_names[int(nodes)],order,a,b);
    check(std::isfinite(order) && order>(method==time_integrator::ssprk3 ? 2.75 : 3.7),
        "insufficient temporal order for evolving DG entropy wave");
    initial(coarse.get());
    for (int f=0;f<fields;++f) {
        long double diff=0,scale=0;
        for (int c=0;c<cells;++c) {
            diff+=u[f*modes*cells+c]-coarse[f*modes*cells+c];
            scale+=std::abs(coarse[f*modes*cells+c]);
        }
        check(std::abs(diff)<2.e-13*scale,"nonconservative periodic DG update");
    }
}
}

int main(int argc,char** argv) {
    const bool cuda=argc==2 && std::string_view(argv[1])=="cuda";
#ifdef OCTOTIGER_HAVE_CUDA
    if (cuda) {
        int devices;
        const auto status=cudaGetDeviceCount(&devices);
        if (status==cudaErrorNoDevice || status==cudaErrorInsufficientDriver ||
                (status==cudaSuccess && !devices)) return 77;
        if (status!=cudaSuccess) return 1;
    }
#else
    if (cuda) return 77;
#endif
    try {
        sharp_fv_readout();
        gravity_options(cuda,{time_integrator::ssprk54,modal_limiter::linear,node_rule::lobatto,fv_fallback::always});
        gravity_options(cuda,{time_integrator::ssprk104,modal_limiter::oe,node_rule::lobatto,fv_fallback::automatic});
        for (const auto method:{time_integrator::ssprk3,time_integrator::ssprk54,
                time_integrator::ssprk104,time_integrator::ader})
            for (const auto nodes:{node_rule::legendre,node_rule::lobatto}) run(cuda,method,nodes);
    } catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what());return 1; }
}

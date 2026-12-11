// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/pan_dg.hpp"
#include "octotiger/unitiger/pan_dg_gravity.hpp"
#include "octotiger/unitiger/pan_dg_poisson.hpp"
#ifdef OCTOTIGER_HAVE_CUDA
#include <cuda_runtime_api.h>
#endif
#include <cmath>
#include <cstdio>
#include <string_view>

using namespace octotiger::pan_dg;
namespace {
constexpr int n=4, cells=n*n*n, count=modes*cells;
constexpr double pi=3.14159265358979323846, dx=2.0/n, gamma_gas=2.0;
constexpr double k2=3*pi*pi, coupling=4*k2, growth=3*pi; // sqrt(coupling-k²)
constexpr double dt=0.002;
struct integrals {
    double mass, gas, binding, amplitude;
    double total() const { return gas+binding; }
};

// Integrate binding energy independently of the RK state and energy conversions,
// using the diagonal Legendre mass matrix and a fresh solve from the density.
integrals measure(const double* state,const double* cosine) {
    auto rhs=allocate_field(count), phi=allocate_field(count);
    for (int i=0; i<count; ++i) rhs[i]=coupling*state[i];
    periodic_poisson(n,dx).solve(rhs.get(),phi.get());
    long double mass=0, gas=0, binding=0, amp=0;
    for (int c=0; c<cells; ++c) {
        mass+=state[c];
        gas+=state[4*count+c];
    }
    for (int m=0; m<modes; ++m) for (int c=0; c<cells; ++c) {
        const int i=m*cells+c;
        const double density=state[i]-(m==0);
        binding+=0.5*density*phi[i]/inv_mass(m);
        amp+=2*density*cosine[i]/inv_mass(m);
    }
    return {double(mass/cells),double(gas/cells),double(binding/cells),double(amp/cells)};
}

void initialize(bool rest,double* state,double* rho_eq,double* p_eq,double* cosine) {
    std::fill_n(state,fields*count,0.0);
    for (int c=0; c<cells; ++c) for (int m=0; m<modes; ++m) {
        const int id=m*cells+c;
        cosine[id]=0;
        double p=0.0;
        for (int a=0; a<nq; ++a) for (int b=0; b<nq; ++b) for (int d=0; d<nq; ++d) {
            const double x=node(a), y=node(b), z=node(d);
            const double phase=pi*dx*(c/(n*n)+c/n%n+c%n+1.5+0.5*(x+y+z));
            const double w=0.125*weight(a)*weight(b)*weight(d)*inv_mass(m)*basis(m,x,y,z);
            const double cs=std::cos(phase), rho=1+(rest ? 0.15 : 0.02)*cs;
            const double pressure=rest ? 0.5*coupling/k2*rho*rho : 1/gamma_gas+0.02*cs;
            const double velocity=rest ? 0 : -0.02*growth*pi/k2*std::sin(phase);
            cosine[id]+=w*cs;
            state[id]+=w*rho;
            for (int f=1; f<=3; ++f) state[f*count+id]+=w*rho*velocity;
            p+=w*pressure;
            state[4*count+id]+=w*(pressure/(gamma_gas-1)+1.5*rho*velocity*velocity);
        }
        rho_eq[id]=rest ? state[id] : double(m==0);
        p_eq[id]=rest ? p : double(m==0)/gamma_gas;
    }
}

void check(bool condition,const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void check_preflight() {
    double u[fields*modes]{},rho_ref[modes]{},p_ref[modes]{};
    u[0]=rho_ref[0]=p_ref[0]=1;
    auto accepts=[&](node_rule rule,const double* density,const double* pressure) {
        try { return gravity_cells(u,density,pressure,1,1.,gamma_gas,1.,1.,1,rule)==1; }
        catch (const std::domain_error&) { return false; }
    };
    // Positive throughout the cell even though the coefficient envelope
    // crosses zero. The exact nodal fallback must accept it.
    u[4*modes]=2;
    u[4*modes+4]=3;
    check(accepts(node_rule::lobatto,nullptr,nullptr),"valid quadratic rejected");
    u[4*modes+4]=0;
    // .93-xy is positive on the Gauss volume and face nodes, and negative
    // at two tensor Lobatto corners. Exercise both gas and reference checks.
    u[4*modes]=.93;
    u[4*modes+5]=-1;
    check(accepts(node_rule::legendre,nullptr,nullptr) &&
        !accepts(node_rule::lobatto,nullptr,nullptr),"wrong gas-pressure node set");
    u[4*modes+5]=0;
    p_ref[0]=.93;
    p_ref[5]=-1;
    check(accepts(node_rule::legendre,rho_ref,p_ref) &&
        !accepts(node_rule::lobatto,rho_ref,p_ref),"wrong reference-pressure node set");
    u[modes+12]=std::numeric_limits<double>::quiet_NaN();
    check(!accepts(node_rule::legendre,nullptr,nullptr),"nonfinite momentum accepted");
}

void run(bool cuda,bool rest,time_integrator method) {
    auto state=allocate_field(fields*count), initial=allocate_field(fields*count);
    auto rho=allocate_field(count), p=allocate_field(count), cosine=allocate_field(count);
    initialize(rest,state.get(),rho.get(),p.get(),cosine.get());
    std::copy_n(state.get(),fields*count,initial.get());
    const auto before=measure(state.get(),cosine.get());
    double reported_energy;
    evolution_options options;
    options.integrator=method;
    const auto advance = [&](double* u,bool device,int steps,double timestep=dt) {
#ifdef OCTOTIGER_HAVE_CUDA
        if (device) {
            advance_gravity_cuda(u,rho.get(),p.get(),n,dx,gamma_gas,coupling,timestep,steps,&reported_energy,options);
            return;
        }
#endif
        advance_gravity_simd(u,rho.get(),p.get(),n,dx,gamma_gas,coupling,timestep,steps,1,&reported_energy,options);
    };
    for (int checkpoint=1; checkpoint<=2; ++checkpoint) {
        advance(state.get(),cuda,3);
        const auto now=measure(state.get(),cosine.get());
        check(std::abs(reported_energy-now.total()*cells*dx*dx*dx)<2e-11,
            "conserved energy field disagrees with gas and binding energy");
        double max_change=0;
        for (int i=0; i<fields*count; ++i) {
            check(std::isfinite(state[i]),"nonfinite DG coefficient");
            max_change=std::max(max_change,std::abs(state[i]-initial[i]));
        }
        std::printf("%s step %d: max modal change %.3g, gas %.6g, binding %.6g, total drift %.3g\n",
            rest ? "polytrope" : "Jeans",3*checkpoint,max_change,now.gas-before.gas,
            now.binding-before.binding,now.total()-before.total());
        check(std::abs(now.mass-before.mass)<2e-13,"mass drift");
        check(std::abs(now.total()-before.total())<2e-12,"total energy drift");
        if (rest) {
            check(max_change<2e-12,"hydrostatic equilibrium drift");
        } else {
            check(now.binding-before.binding < -1e-5 && now.gas-before.gas > 1e-5,
                "expected gas and gravitational energy exchange");
            const double expected=before.amplitude*std::expm1(growth*3*dt*checkpoint);
            check(std::abs((now.amplitude-before.amplitude)-expected)<0.12*expected,
                "density did not grow at the Jeans rate");
        }
    }
    if (!rest && method==time_integrator::ader && !cuda) {
        auto coarse=allocate_field(fields*count),medium=allocate_field(fields*count);
        std::copy_n(initial.get(),fields*count,coarse.get());
        std::copy_n(initial.get(),fields*count,medium.get());
        std::copy_n(initial.get(),fields*count,state.get());
        advance(coarse.get(),false,2,4*dt);
        advance(medium.get(),false,4,2*dt);
        advance(state.get(),false,8,dt);
        double a=0,b=0;
        for (int i=0;i<fields*count;++i) {
            a=std::max(a,std::abs(coarse[i]-medium[i]));
            b=std::max(b,std::abs(medium[i]-state[i]));
        }
        const double order=std::log2(a/b);
        std::printf("ADER self-gravity temporal differences %.4g, %.4g, order %.3f\n",a,b,order);
        check(b>0 && std::isfinite(order) && order>3.6,"insufficient ADER temporal order with evolving gravity");
    }
    if (cuda) {
        advance(initial.get(),false,6);
        for (int i=0; i<fields*count; ++i)
            check(std::abs(initial[i]-state[i])<3e-11,"SIMD/CUDA modal mismatch");
    }
}
}

int main(int argc,char** argv) {
    bool cuda=false;
    time_integrator method=time_integrator::ssprk3;
    for (int i=1;i<argc;++i) {
        if (std::string_view(argv[i])=="cuda") cuda=true;
        else if (std::string_view(argv[i])=="ader") method=time_integrator::ader;
        else return 2;
    }
#ifdef OCTOTIGER_HAVE_CUDA
    if (cuda) {
        int devices=0;
        const auto status=cudaGetDeviceCount(&devices);
        if (status==cudaErrorNoDevice || status==cudaErrorInsufficientDriver ||
            (status==cudaSuccess && devices==0)) return 77;
        if (status!=cudaSuccess) { std::fprintf(stderr,"%s\n",cudaGetErrorString(status)); return 1; }
    }
#else
    if (cuda) return 77;
#endif
    try { check_preflight(); run(cuda,true,method); run(cuda,false,method); }
    catch (const std::exception& error) { std::fprintf(stderr,"%s\n",error.what()); return 1; }
    return 0;
}

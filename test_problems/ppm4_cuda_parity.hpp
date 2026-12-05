// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/ppm4_cuda_kernels.hpp"
#include <cstdio>
#include <memory>
#include <vector>

namespace ppm4_test {
using namespace octotiger::ppm4::gpu;

inline void check(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
struct release {
    void operator()(void* p) const { cudaFree(p); }
};
template<class T>
auto allocate(std::size_t n) {
    T* p;
    check(cudaMalloc(&p,n*sizeof(T)));
    return std::unique_ptr<T,release>(p);
}

template<int N,class Phys,class State,class X,class Flux,class Step>
void verify(const State& u,const X& x,double omega,Flux& flux,const Step& step) {
    // Run a second, materially discontinuous block in the first batch to
    // exercise distinct interleaved EOS states, rotating faces and donor fallback.
    static bool first=true;
    const int count=first ? 2 : 1, nf=static_cast<int>(u.size());
    constexpr variant kernel=variant::OCTOTIGER_PPM4_CUDA_KERNEL;
    const layout b{N,nf};
    auto input=octotiger::ppm4::workspace(std::size_t(count)*b.input());
    auto output=octotiger::ppm4::workspace(std::size_t(count)*b.output());
    const auto pack=[&](int slice,const State& state,double rotation) {
        double* dest=input.get()+slice*b.input();
        for (int f=0; f<nf; ++f) std::copy_n(state[f].data(),b.cells(),dest+f*b.cells());
        const int p=b.pitch(), stride[3]={p*p,p,1};
        for (int d=0; d<3; ++d) for (int n=0;n<p;++n)
            dest[nf*b.cells()+d*p+n]=x[d][n*stride[d]];
        dest[b.input()-2]=x[0][p*p]-x[0][0];
        dest[b.input()-1]=rotation;
    };
    pack(0,u,omega);
    Step jump_step;
    Flux jump_flux;
    if (first) {
        eos_config cfg;
        cfg.gamma=Phys::fgamma_; cfg.dual_switch=Phys::de_switch_1;
        cfg.A=Phys::A_; cfg.B=Phys::B_; cfg.gas=Phys::IPR_IC_; cfg.radiation=Phys::IPR_RC_;
        cfg.tolerance=Phys::IPR_NR_tol; cfg.energy_floor=Phys::IPR_eint_floor;
        cfg.iterations=Phys::IPR_NR_maxiter;
        std::copy_n(Phys::mu_,nf-Phys::spc_i,cfg.mu);
        initialize_eos(0,cfg,cfg.radiation!=0. ? nf-Phys::spc_i : 0);
        State material=u;
        for (int i=0;i<b.cells();++i) {
            // The inclined contact crosses all three sets of Cartesian faces.
            const bool high=x[0][i]-.73*x[1][i]+.24*x[2][i]>.13;
            const double rho=high ? 1. : .125, p=high ? 1. : .1;
            const double vel[3]={.27+.32*x[0][i],-.11+.09*x[1][i],.06-.21*x[2][i]};
            material[0][i]=rho;
            material[1][i]=p/(Phys::fgamma_-1.);
            material[2][i]=std::pow(p/(Phys::fgamma_-1.),1./Phys::fgamma_);
            for (int d=0;d<3;++d) {
                material[4+d][i]=rho*vel[d];
                material[1][i]+=.5*material[4+d][i]*vel[d];
            }
            for (int f=Phys::spc_i;f<nf;++f)
                material[f][i]=(f==Phys::spc_i+int(high)) ? rho : 0.;
        }
        constexpr double rotation=.41;
        pack(1,material,rotation);
        jump_flux=flux;
        octotiger::ppm4::block_flux<N,3,Phys>(material,x,rotation,jump_flux,jump_step);
    }
    auto di=allocate<double>(std::size_t(count)*b.input());
    auto dout=allocate<double>(std::size_t(count)*b.output());
    auto work=allocate<double>(std::size_t(count)*b.work(kernel));
    auto status=allocate<int>(count);
    check(cudaMemcpy(di.get(),input.get(),std::size_t(count)*b.input()*sizeof(double),cudaMemcpyHostToDevice));
    check(launch(kernel,b,count,di.get(),dout.get(),work.get(),status.get(),nullptr));
    check(cudaMemcpy(output.get(),dout.get(),std::size_t(count)*b.output()*sizeof(double),cudaMemcpyDeviceToHost));
    const auto read=[&](int slice,Flux& f,const Step& ts) {
        const double* data=output.get()+slice*b.output();
        const double* peak=data+3*nf*b.faces();
        double max_error=0.;
        const auto compare=[&](double a,double g) {
            const double error=std::abs(g-a)/std::max(1.,std::abs(a));
            if (!std::isfinite(error) || error>3.e-12) {
                std::fprintf(stderr,"CUDA PPM4 parity failure in slice %d: CPU %.17g GPU %.17g\n",slice,a,g);
                throw std::runtime_error("CUDA PPM4 parity failure");
            }
            max_error=std::max(max_error,error);
        };
        compare(ts.a,peak[0]);
        // Distinct floating-point instruction sequences can select different
        // faces when multiple MMS planes have indistinguishable CFL maxima.
        if (slice || (peak[1]==ts.dim && peak[2]==ts.x && peak[3]==ts.y && peak[4]==ts.z)) {
            compare(ts.dim,peak[1]); compare(ts.x,peak[2]); compare(ts.y,peak[3]); compare(ts.z,peak[4]);
            for (int q=0;q<nf;++q) { compare(ts.ul[q],peak[5+q]); compare(ts.ur[q],peak[5+nf+q]); }
        }
        for (int d=0;d<3;++d) for (int q=0;q<nf;++q)
            for (int n=0;n<=N;++n) for (int y=0;y<N;++y) for (int z=0;z<N;++z) {
                const int i=d==0 ? n : y, j=d==0 ? y : d==1 ? n : z, k=d==2 ? n : z;
                double& cpu=f[d][q][(i*(N+1)+j)*(N+1)+k];
                const double gpu=data[(d*nf+q)*b.faces()+(n*N+y)*N+z];
                compare(cpu,gpu);
                cpu=gpu; // Convergence and shared-face checks use device results.
            }
        if (first) std::fprintf(stderr,"%s max scaled CPU/GPU difference %.3g\n",
            slice ? "Rotating inclined contact" : "Smooth MMS",max_error);
    };
    read(0,flux,step);
    if (first) read(1,jump_flux,jump_step);
    first=false;
}
} // namespace ppm4_test

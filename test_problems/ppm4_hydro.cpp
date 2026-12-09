// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/ppm4_block.hpp"
#if OCTOTIGER_PPM4_CPU_KERNEL > 0
#include "octotiger/unitiger/ppm4_cpu_candidates.hpp"
#endif
#ifdef PPM4_CUDA_TEST
#include "ppm4_cuda_parity.hpp"
#endif

#include <complex>
#include <cstdio>
#include <vector>

namespace {
constexpr int fields=12, N=8, BW=3, h=N+2*BW, fn=N+1;
constexpr double pi=3.14159265358979323846;

struct gas {
    static constexpr int rho_i=0,egas_i=1,tau_i=2,pot_i=3,sx_i=4,spc_i=sx_i+3;
    static constexpr double fgamma_=1.4,de_switch_1=.001,A_=0.,B_=1.,IPR_IC_=0.,
        IPR_RC_=0.,IPR_NR_tol=1.e-14,IPR_eint_floor=0.;
    static constexpr int IPR_NR_maxiter=50;
    static constexpr double mu_[5]={1,1,1,1,1};
};
struct timestep {
    double a=0.,x,y,z;
    int dim;
    std::vector<double> ul,ur;
};
using values=std::array<double,fields>;
using modes=std::array<std::array<std::complex<double>,fields>,5>;

// All Euler fields and fluxes are trigonometric polynomials of degree <=4.
// Evaluate their Fourier coefficients once, then integrate each mode over
// the volume analytically and differentiate its flux by its wave number.
void coefficients(modes& um,modes& fm) {
    constexpr int samples=16;
    for (int m=0;m<5;++m) {
        um[m].fill(0.);fm[m].fill(0.);
        for (int sample=0;sample<samples;++sample) {
            const double t=2*pi*sample/samples;
            const double rho=1.+.15*std::sin(t+.13),p=1.+.1*std::cos(t-.4);
            const double vel[3]={.28+.15*std::sin(t),.17+.12*std::cos(t),-.08+.11*std::sin(t+.8)};
            const double sum=vel[0]+vel[1]+vel[2];
            values u{},flux{};
            u[0]=rho;u[1]=p/(gas::fgamma_-1.);u[2]=1.;
            for (int d=0;d<3;++d) {u[4+d]=rho*vel[d];u[1]+=.5*u[4+d]*vel[d];}
            for (int species=0;species<5;++species) u[gas::spc_i+species]=rho*(species+1)/15.;
            for (int f=0;f<fields;++f) flux[f]=sum*u[f];
            flux[1]+=sum*p;
            for (int d=0;d<3;++d) flux[4+d]+=p;
            const auto weight=std::polar(1./samples,-m*t);
            for (int f=0;f<fields;++f) {um[m][f]+=weight*u[f];fm[m][f]+=weight*flux[f];}
        }
    }
}

// The state depends on x+y+z. At fixed mesh spacing all blocks with the
// same sum of block coordinates are translates, so one block per phase
// represents the full periodic mesh in the five Euler-component norms.
std::array<double,5> errors(int n,const modes& um,const modes& fm) {
    std::vector<values> exact,divergence;
    for (int j=0;j<n;++j) {
        values u{},df{};
        for(int m=0;m<5;++m) {
            const double sinc=m ? std::sin(m*pi/n)/(m*pi/n) : 1.;
            const auto factor=std::polar((m ? 2. : 1.)*sinc*sinc*sinc,2*pi*m*(j+1.5)/n);
            for(int f=0;f<fields;++f) {
                u[f]+=std::real(factor*um[m][f]);
                df[f]+=std::real(std::complex<double>(0.,2*pi*m)*factor*fm[m][f]);
            }
        }
        exact.push_back(u);divergence.push_back(df);
    }
    using buffers=std::vector<std::vector<double>>;
    buffers u(fields),x(3);
    for(auto& field:u) field.reserve(h*h*h);
    for(auto& field:x) field.reserve(h*h*h);
    std::array<buffers,3> flux;
    for(auto& f:flux) f=buffers(fields,std::vector<double>(fn*fn*fn));
    const int measured[5]={0,4,5,6,1};
    std::array<double,5> error{};
    std::array<std::array<double,N*N>,5> first{},previous{};
    for(int block=0;block<n;block+=N) {
        for(auto& field:u) field.clear();
        for(auto& field:x) field.clear();
        for(int i=-BW;i<N+BW;++i)for(int j=-BW;j<N+BW;++j)for(int k=-BW;k<N+BW;++k) {
            const int phase=((block+i+j+k)%n+n)%n;
            for(int f=0;f<fields;++f) u[f].push_back(exact[phase][f]);
            x[0].push_back((block+i+.5)/n);x[1].push_back((j+.5)/n);x[2].push_back((k+.5)/n);
        }
        timestep step;
#if defined(PPM4_KOKKOS_TEST)
        octotiger::ppm4::block_flux_kokkos<OCTOTIGER_PPM4_CPU_KERNEL,N,BW,gas>(u,x,0.,flux,step);
#elif OCTOTIGER_PPM4_CPU_KERNEL > 0
        octotiger::ppm4::block_flux_candidate<OCTOTIGER_PPM4_CPU_KERNEL,N,BW,gas>(u,x,0.,flux,step);
#else
        octotiger::ppm4::block_flux<N,BW,gas>(u,x,0.,flux,step);
#endif
#ifdef PPM4_CUDA_TEST
        ppm4_test::verify<N,gas>(u,x,0.,flux,step);
#endif
        for(int j=0;j<N;++j)for(int k=0;k<N;++k)for(int q=0;q<5;++q) {
            const int f=measured[q],face=j*fn+k,pos=j*N+k;
            if(!block) first[q][pos]=flux[0][f][face];
            else if(previous[q][pos]!=flux[0][f][face]) throw std::runtime_error("shared x-face flux mismatch");
            previous[q][pos]=flux[0][f][N*fn*fn+face];
            if(block+N==n && previous[q][pos]!=first[q][pos]) throw std::runtime_error("periodic x-face flux mismatch");
        }
        for(int i=0;i<N;++i)for(int j=0;j<N;++j)for(int k=0;k<N;++k) {
            const int cell=(i*fn+j)*fn+k,phase=(block+i+j+k)%n;
            for(int q=0;q<5;++q) {
                const int f=measured[q];
                const double deriv=n*((flux[0][f][cell+fn*fn]-flux[0][f][cell])
                    +(flux[1][f][cell+fn]-flux[1][f][cell])+(flux[2][f][cell+1]-flux[2][f][cell]));
                error[q]+=std::abs(deriv-divergence[phase][f]);
            }
        }
    }
    for(double& value:error) value/=n*N*N;
    return error;
}
}

int main() {
#ifdef PPM4_CUDA_TEST
    int devices=0;
    const auto status=cudaGetDeviceCount(&devices);
    if (status==cudaErrorNoDevice || status==cudaErrorInsufficientDriver) return 77;
    ppm4_test::check(status);
    if (!devices || fields>octotiger::ppm4::gpu::max_fields) return 77;
#endif
    modes um,fm;coefficients(um,fm);
    std::array<double,5> previous;
    std::puts("n,rho_L1,mx_L1,my_L1,mz_L1,E_L1,min_order");
    for(int n:{16,32,64,128}) {
        const auto result=errors(n,um,fm);
        double order=100.;
        for(int q=0;q<5;++q) {
            if (!(result[q]>0.) || !std::isfinite(result[q])) return 1;
            if(n>16) order=std::min(order,std::log2(previous[q]/result[q]));
        }
        std::printf("%d,%.9g,%.9g,%.9g,%.9g,%.9g,%.6f\n",n,result[0],result[1],result[2],result[3],result[4],n>16?order:0.);
        if(n==128 && (!(order>3.7) || !std::isfinite(order)))return 1;
        previous=result;
    }
}

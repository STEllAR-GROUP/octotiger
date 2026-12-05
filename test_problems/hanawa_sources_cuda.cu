#include "octotiger/gravity/hanawa_cuda.hpp"
#include "octotiger/gravity/hanawa_sources.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>

using namespace octotiger::hanawa;
using namespace octotiger::hanawa::cuda;

namespace {
void check(cudaError_t e) {
    if (e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
}

int main() {
    constexpr int count=2;
    std::unique_ptr<double[]> in(new double[count*input_size]), out(new double[count*output_size]);
    for (int b=0; b<count; ++b) {
        double* p=in.get()+b*input_size;
        for (int c=0; c<metadata; ++c)
            p[c]=1.+0.1*std::sin(0.016*c+0.17*b)+0.012*std::cos(0.005*c*c);
        p[metadata]=0.13;
        p[metadata+1]=-0.5; p[metadata+2]=0.1; p[metadata+3]=0.7;
        p[metadata+4]=0.31*b;
    }
    double* di;
    double* dout;
    check(cudaMalloc(&di,count*input_size*sizeof(double)));
    check(cudaMalloc(&dout,count*output_size*sizeof(double)));
    check(cudaMemcpy(di,in.get(),count*input_size*sizeof(double),cudaMemcpyHostToDevice));
    check(launch(di,dout,count,nullptr));
    check(cudaMemcpy(out.get(),dout,count*output_size*sizeof(double),cudaMemcpyDeviceToHost));
    check(cudaFree(di));
    check(cudaFree(dout));
    double max_error=0.;
    for (int b=0; b<count; ++b) for (int c=0; c<cells; ++c) {
        const int i=c/(n*n), j=c/n%n, k=c%n;
        const double* p=in.get()+b*input_size;
        const double* phi=p+((i+3)*(n+6)+j+3)*(n+6)+k+3;
        const double* rho=p+phi_size+((i+1)*(n+2)+j+1)*(n+2)+k+1;
        const double* mass=p+phi_size+rho_size+((i+1)*(n+3)+j+1)*(n+3)+k+1;
        const double h=p[metadata];
        const direction_source s[]={
            source<0,n,n+2>(phi,rho,mass,1./h,h),
            source<1,n,n+2>(phi,rho,mass+mass_size,1./h,h),
            source<2,n,n+2>(phi,rho,mass+2*mass_size,1./h,h)};
        const double x[]={p[metadata+1]+(i+0.5)*h,p[metadata+2]+(j+0.5)*h,p[metadata+3]+(k+0.5)*h};
        double reference[7]={};
        for (int d=0; d<3; ++d) {
            const int a=(d+1)%3, t=(d+2)%3;
            reference[d]=s[d].force;
            reference[3+a]+=x[t]*s[d].force+s[d].moment_a;
            reference[3+t]-=x[a]*s[d].force-s[d].moment_b;
            reference[6]+=s[d].work;
        }
        reference[6]+=p[metadata+4]*reference[5];
        for (int f=0; f<7; ++f) {
            const double err=std::abs(reference[f]-out[b*output_size+f*cells+c]);
            if (!std::isfinite(err)) return 1;
            max_error=std::max(err,max_error);
        }
    }
    std::printf("Maximum CPU/CUDA force, torque and work difference %.4g\n",max_error);
    return max_error<2.e-13 ? 0 : 1;
}

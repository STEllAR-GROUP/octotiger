#include "octotiger/gravity/hanawa_cuda.hpp"
#include "octotiger/gravity/hanawa_sources.hpp"

namespace octotiger::hanawa::cuda {
namespace {
#ifndef NDEBUG
__global__ void poison_output(double* output, int size) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<size) output[i]=__longlong_as_double(0x7ff0000000000001LL);
}
#endif
__global__ void evaluate(const double* __restrict__ input, double* __restrict__ output) {
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    if (c>=cells) return;
    const int block=blockIdx.y, i=c/(n*n), j=c/n%n, k=c%n;
    const double* base=input+block*input_size;
    const double* params=base+metadata;
    const double* p=base+((i+3)*(n+6)+j+3)*(n+6)+k+3;
    const double* rho=base+phi_size+((i+1)*(n+2)+j+1)*(n+2)+k+1;
    const double* m=base+phi_size+rho_size+((i+1)*(n+3)+j+1)*(n+3)+k+1;
    const double h=params[0], inv_h=1./h;
    const auto sx=source<0,n,n+2>(p,rho,m,inv_h,h);
    const auto sy=source<1,n,n+2>(p,rho,m+mass_size,inv_h,h);
    const auto sz=source<2,n,n+2>(p,rho,m+2*mass_size,inv_h,h);
    const double x=params[1]+(i+0.5)*h, y=params[2]+(j+0.5)*h, z=params[3]+(k+0.5)*h;
    double* out=output+block*output_size+c;
    out[0*cells]=sx.force;
    out[1*cells]=sy.force;
    out[2*cells]=sz.force;
    out[3*cells]=y*sz.force-z*sy.force+sz.moment_a+sy.moment_b;
    out[4*cells]=z*sx.force-x*sz.force+sx.moment_a+sz.moment_b;
    const double torque_z=x*sy.force-y*sx.force+sy.moment_a+sx.moment_b;
    out[5*cells]=torque_z;
    out[6*cells]=sx.work+sy.work+sz.work+params[4]*torque_z;
}
}
cudaError_t launch(const double* input, double* output, int count, cudaStream_t stream) {
    constexpr int threads=128;
#ifndef NDEBUG
    const int size=count*output_size;
    poison_output<<<(size+threads-1)/threads,threads,0,stream>>>(output,size);
    if (auto status=cudaGetLastError(); status!=cudaSuccess) return status;
#endif
    evaluate<<<dim3((cells+threads-1)/threads,count),threads,0,stream>>>(input,output);
    return cudaGetLastError();
}
}

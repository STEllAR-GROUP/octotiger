// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/pan_linear.hpp"
#include <cuda_runtime.h>
#include <stdexcept>
#include <memory>

namespace octotiger::pan_dg {
namespace {
struct periodic_neighbors {
    linear_state view;
    std::size_t c;
    int n;
    __device__ double operator()(int axis,int side,double* w) const {
        linear_mean(view,periodic_linear_neighbor(c,n,axis,side),w);
        return 1;
    }
};
__global__ void linear_periodic_kernel(linear_state v,int n,int* invalid) {
    const auto c=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (c>=v.cells) return;
    double mean[fields];
    linear_primitive(v,c,mean);
    if (!(mean[0]>0 && mean[4]>0 && ::isfinite(mean[0]+mean[4]))) {
        atomicExch(invalid,1);
        return;
    }
    linear_cell(v,c,periodic_neighbors{v,c,n});
}
__global__ void linear_leaf_kernel(linear_state v,const double* means,linear_leaf_faces faces,int n) {
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    if (std::size_t(c)<v.cells) linear_cell(v,c,linear_leaf_neighbor{v,means,faces,n,c});
}

void checked(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
}

void limit_linear_periodic_cuda(double* state,double*,int n,double gamma,bool cell_major,
        int* invalid,const double* rho_eq,const double* gas_eq,double* gas) {
    const auto cells=std::size_t(n)*n*n;
    linear_state v{state,gas,rho_eq,gas_eq,cells,gamma,cell_major};
    linear_periodic_kernel<<<(cells+127)/128,128>>>(v,n,invalid);
    const auto status=cudaGetLastError();
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void limit_linear_leaf_cuda(linear_state host,const double* means,const linear_leaf_faces& halo,int n) {
    const auto span=modes*host.cells, dofs=(fields+int(host.dual_energy))*span, plane=std::size_t(fields)*n*n;
    auto faces=halo;
    auto size=dofs+fields*host.cells+span*(int(host.rho_eq!=nullptr)+int(host.gas_eq!=nullptr)+int(host.gas_energy!=nullptr));
    for (auto* face:halo.ghost) if (face) size+=plane;
    double* data;
    checked(cudaMalloc(&data,size*sizeof(double)));
    std::unique_ptr<double,decltype(&cudaFree)> owner(data,&cudaFree);
    auto upload=[&](const double* from,std::size_t length) -> double* {
        if (!from) return nullptr;
        auto* target=data;
        checked(cudaMemcpy(target,from,length*sizeof(double),cudaMemcpyHostToDevice));
        data+=length;
        return target;
    };
    const linear_state v{upload(host.state,dofs),upload(host.gas_energy,span),upload(host.rho_eq,span),
        upload(host.gas_eq,span),host.cells,host.gamma,host.cell_major,host.dual_energy,host.sw1};
    const double* device_means=upload(means,fields*host.cells);
    for (int f=0;f<6;++f) faces.ghost[f]=upload(halo.ghost[f],plane);
    linear_leaf_kernel<<<(host.cells+127)/128,128>>>(v,device_means,faces,n);
    checked(cudaGetLastError());
    checked(cudaMemcpy(host.state,v.state,dofs*sizeof(double),cudaMemcpyDeviceToHost));
    if (host.gas_energy) checked(cudaMemcpy(host.gas_energy,v.gas_energy,span*sizeof(double),cudaMemcpyDeviceToHost));
}

}

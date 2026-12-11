// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/pan_octree_oe_kernel.hpp"
#include <cuda_runtime.h>
#include <memory>
#include <stdexcept>

namespace octotiger::pan_dg {
namespace {
__global__ void score_faces(const double* perturb,oe_faces faces,int n,int axis,double* scores) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<(n+1)*n*n) oe_face(perturb,faces,n,axis,i,scores+4*i);
}
__global__ void collect_faces(double* factors,const double* scores,const double* wave,
        int n,int axis,double dt_over_dx) {
    const int cell=blockIdx.x*blockDim.x+threadIdx.x;
    if (cell<n*n*n) oe_accumulate(factors,scores,wave,n,axis,cell,dt_over_dx);
}
void cuda_check(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
struct device_delete { void operator()(double* ptr) const { cudaFree(ptr); } };
#ifndef NDEBUG
__global__ void poison_oe(double* p,std::size_t count) {
    const std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i<count) p[i]=__longlong_as_double(0x7ff0000000000001ll);
}
#endif
}
void octree_oe_factors_cuda(const double* perturb,const oe_faces& faces,const double* wave,
        int n,double dt_over_dx,double* corrections) {
    const int cells=n*n*n, faces_per_axis=(n+1)*n*n;
    const int face_words=fields*modes*n*n;
    int halo_count=0;
    for (int side=0;side<6;++side) if (faces.ghost[side]) halo_count+=faces.finer[side]?4:1;
    const std::size_t words=(fields*modes+6)*std::size_t(cells)+4*faces_per_axis+halo_count*face_words;
    double* ptr;
    cuda_check(cudaMalloc(&ptr,words*sizeof(double)));
    std::unique_ptr<double,device_delete> allocation(ptr);
    constexpr int threads=64;
#ifndef NDEBUG
    poison_oe<<<(words+threads-1)/threads,threads>>>(ptr,words);
    cuda_check(cudaGetLastError());
#endif
    auto* speeds=ptr+fields*modes*cells;
    auto* factors=speeds+3*cells;
    auto* scores=factors+3*cells;
    auto* halos=scores+4*faces_per_axis;
    cuda_check(cudaMemcpy(ptr,perturb,fields*modes*cells*sizeof(double),cudaMemcpyHostToDevice));
    cuda_check(cudaMemcpy(speeds,wave,3*cells*sizeof(double),cudaMemcpyHostToDevice));
    oe_faces device_faces=faces;
    for (int side=0;side<6;++side) if (faces.ghost[side]) {
        const int words=face_words*(faces.finer[side]?4:1);
        cuda_check(cudaMemcpy(halos,faces.ghost[side],words*sizeof(double),cudaMemcpyHostToDevice));
        device_faces.ghost[side]=halos;
        halos+=words;
    }
    for (int axis=0;axis<3;++axis) {
        score_faces<<<(faces_per_axis+threads-1)/threads,threads>>>(ptr,device_faces,n,axis,scores);
        cuda_check(cudaGetLastError());
        collect_faces<<<(cells+threads-1)/threads,threads>>>(factors,scores,speeds,n,axis,dt_over_dx);
        cuda_check(cudaGetLastError());
    }
    cuda_check(cudaMemcpy(corrections,factors,3*cells*sizeof(double),cudaMemcpyDeviceToHost));
}
}

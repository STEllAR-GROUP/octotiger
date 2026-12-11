// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/gravity/pan_ldg_operator.hpp"
#include "octotiger/unitiger/pan_dg.hpp"
#include "octotiger/unitiger/pan_dg_octree_rhs.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>

int main() {
    using namespace octotiger::pan_dg;
    int devices=0;
    const cudaError_t status=cudaGetDeviceCount(&devices);
    if (status==cudaErrorNoDevice || status==cudaErrorInsufficientDriver ||
            (status==cudaSuccess && devices==0)) return 77;
    if (status!=cudaSuccess) {
        std::cerr<<cudaGetErrorString(status)<<'\n';
        return 1;
    }
    constexpr int n=3, cells=n*n*n, length=modes*cells, face_length=face_modes*n*n;
    constexpr double inv_dx=7.5;
    auto phi=allocate_field(length), grad=allocate_field(3*length), cuda_grad=allocate_field(3*length);
    auto cuda_action=allocate_field(length), faces=allocate_field(9*face_length);
    for (int m=0;m<modes;++m) for (int c=0;c<cells;++c)
        phi[m*cells+c]=m ? std::sin(0.37*c+0.29*m) : 0.0;
    // An exterior corner leaf has three physical walls and three neighbor
    // faces. Each neighbor provides both phi and its normal gradient trace.
    ldg_octree_traces traces{};
    for (int side=0;side<6;++side) {
        const int axis=side/2;
        auto* begin=faces.get()+(3*axis+(side%2))*face_length;
        const int size=(side%2 ? 2 : 1)*face_length;
        for (int i=0;i<size;++i) begin[i]=0.23*std::cos(0.17*i+0.81*side);
        if (side%2) traces.ghost[side]=begin;
        else traces.wall[side]=begin;
    }
    octree_ldg_gradient_cuda(phi.get(),traces,n,inv_dx,cuda_grad.get());
    octree_ldg_action_cuda(phi.get(),cuda_grad.get(),traces,n,inv_dx,cuda_action.get());
    double error=0, magnitude=0;
    auto compare=[&](double host,double device) {
        if (!std::isfinite(host) || !std::isfinite(device)) {
            error=std::numeric_limits<double>::infinity();
            return;
        }
        error=std::max(error,std::abs(host-device)/std::max(1.0,std::abs(host)));
        magnitude=std::max(magnitude,std::abs(host));
    };
    for (int a=0;a<3;++a) for (int m=0;m<modes;++m) for (int c=0;c<cells;++c) {
        const int i=(a*modes+m)*cells+c;
        grad[i]=octree_ldg_gradient(phi.get(),traces,n,inv_dx,c,m,a);
        compare(grad[i],cuda_grad[i]);
    }
    for (int m=0;m<modes;++m) for (int c=0;c<cells;++c)
        compare(octree_ldg_action(phi.get(),grad.get(),traces,n,inv_dx,c,m),cuda_action[m*cells+c]);
    std::cout<<"LDG operator CPU/CUDA scaled error "<<error<<" magnitude "<<magnitude<<'\n';
    return error<5e-12 && magnitude>1.0 ? 0 : 1;
}

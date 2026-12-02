// Distributed under the Boost Software License, Version 1.0.
#pragma once
#include "octotiger/unitiger/reconstruction_flux.hpp"

namespace unitiger_reconstruction::detail {

// Reconstruct exactly the donor groups the local block flux sweep uses. In
// particular a z-normal sender reconstructs the group containing its endpoint
// so both blocks evaluate their shared face using identical scalar/SIMD traces.
template<class Phys,class Real=double>
std::array<std::vector<Real>,6> owned_face_packets(scheme method,unitiger_riemann::solver solver,simd_options simd,
        const hydro::state_type& u,int n,const std::array<int,3>& stride,int bw,double dx,
        unsigned mask,bool minmod_two) {
    if (mask & ~63u) throw std::out_of_range("WENO trace face mask");
    std::array<std::vector<Real>,6> packets;
    if (!mask) return packets;
    const int nf=static_cast<int>(u.size());
    const bool midpoint=method==scheme::weno1 || method==scheme::weno2;
    for (int face=0; face<6; ++face) if (mask&(1u<<face))
        packets[face].reserve(n*n*nf*(midpoint ? 1 : 4));
    if (midpoint) {
        std::vector<double> trace;
        trace.reserve(nf);
        std::unique_ptr<double[]> prim;
        if (method==scheme::weno2) {
            prim.reset(new double[3*(nf+1)]);
#ifndef NDEBUG
            std::fill_n(prim.get(),3*(nf+1),std::numeric_limits<double>::signaling_NaN());
#endif
        }
        for (int face=0; face<6; ++face) {
            if (!(mask&(1u<<face))) continue;
            const int axis=face/2,side=face%2;
            for (int i=0; i<n; ++i) for (int j=0; j<n; ++j) {
                int xyz[3],t=0;
                for (int d=0; d<3; ++d) xyz[d]=d==axis ? side*(n-1) : (t++==0 ? i : j);
                const int c=(xyz[0]+bw)*stride[0]+(xyz[1]+bw)*stride[1]+(xyz[2]+bw)*stride[2];
                if (method==scheme::weno2)
                    midpoint_trace<true,3,Phys>(trace,u,c,axis,stride[axis],side,minmod_two,prim.get());
                else midpoint_trace<false,3,Phys>(trace,u,c,axis,stride[axis],side,minmod_two,nullptr);
                packets[face].insert(packets[face].end(),trace.begin(),trace.end());
            }
        }
        return packets;
    }
    const bool paired=simd.width==2 || simd.width==8 || simd.layout==hllc_layout::faces;
    const int group=solver==unitiger_riemann::solver::legacy ? 1 :
        paired ? std::min(n,std::max(simd.width,simd.layout==hllc_layout::faces ? 2 : 1)) :
        (n>=4 && simd.width!=1 ? 4 : 1);
    std::unique_ptr<double[]> out(new double[group*24*nf]);
#ifndef NDEBUG
    std::fill_n(out.get(),group*24*nf,std::numeric_limits<double>::signaling_NaN());
#endif
    const auto boundary=[n](int d,int p) {
        return ((p==0 ? 1u : 0u) | (p==n-1 ? 2u : 0u))<<(2*d);
    };
    for (int i=0; i<n; ++i) for (int j=0; j<n; ++j) {
        const unsigned row_faces=mask&(boundary(0,i)|boundary(1,j));
        constexpr unsigned z_faces=3u<<4;
        if (!row_faces && !(mask&z_faces)) continue;
        const int row=(i+bw)*stride[0]+(j+bw)*stride[1]+bw*stride[2];
        for (int k=0; k<n;) {
            const int available=std::min(group,n-k);
            const int length=available>=8 ? 8 : available>=4 ? 4 : paired && available>=2 ? 2 : 1;
            if (row_faces || (mask&(boundary(2,k)|boundary(2,k+length-1)))) {
                reconstruct_group(method,u,row+k,stride,dx,nf,simd.width,length,out.get());
                for (int lane=0; lane<length; ++lane) {
                    const unsigned send=row_faces|(mask&boundary(2,k+lane));
                    for (int face=0; face<6; ++face) if (send&(1u<<face)) {
                        const auto ptr=out.get()+(6*lane+face)*4*nf;
                        packets[face].insert(packets[face].end(),ptr,ptr+4*nf);
                    }
                }
            }
            k+=length;
        }
    }
    return packets;
}

} // namespace unitiger_reconstruction::detail

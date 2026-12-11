// Distributed under the Boost Software License, Version 1.0.
#pragma once
#include "octotiger/unitiger/pan_dg_octree_rhs.hpp"
#include "octotiger/gravity/pan_transfer.hpp"

namespace octotiger::pan_dg {
UNITIGER_HD inline void subdivide_volume(const double* src,int stride,const int* half,
        double* dst,int out_stride) {
    for (int m=0;m<modes;++m) {
        double value=0;
        for (int j=m;j<modes;++j) {
            double coeff=1;
            for (int d=0;d<3;++d) coeff*=half_legendre(degree(j,d),degree(m,d),2*half[d]-1);
            if (coeff!=0) value+=coeff*src[j*stride];
        }
        dst[m*out_stride]=value;
    }
}

UNITIGER_HD inline int mortar_cell(int ij,int child,int n,int& panel) {
    const int x=2*(ij/n)+child/2, y=2*(ij%n)+child%2;
    panel=2*(x/n)+y/n;
    return (x%n)*n+y%n;
}

// Zero inward advection while retaining the interior pressure traction.
template<class T>
UNITIGER_HD inline void diode_flux(const T* u,int axis,bool high,double gamma,T* f) {
    flux(u,axis,gamma,f);
    const auto inward=(high ? u[axis+1] : -u[axis+1])<T(0.0);
    const T p=pressure(u,T(1.0)/u[0],gamma);
    for (int i=0;i<fields;++i) f[i]=select(inward,i==axis+1 ? p : T(0.0),f[i]);
}
}

// Distributed under the Boost Software License, Version 1.0.
#pragma once
#include "octotiger/unitiger/pan_dg_config.hpp"
#include "octotiger/unitiger/pan_dg_numerics.hpp"

namespace octotiger::pan_dg {
UNITIGER_HD constexpr double node(int q,node_rule rule) {
    constexpr double a=0.44721359549995793928;
    return rule==node_rule::legendre ? node(q) : q==0 ? -1.0 : q==1 ? -a : q==2 ? a : 1.0;
}
UNITIGER_HD constexpr double weight(int q,node_rule rule) {
    return rule==node_rule::legendre ? weight(q) : q==0 || q==3 ? 1./6 : 5./6;
}

// Sum-factorized version of the dg4 transform for complete P3. T can be
// either a scalar or a SIMD pack of conserved fields or independent cells.
template<int n,class T>
UNITIGER_HD inline void lobatto_line(const T* c,T* u,int stride=1) {
    T outer_even=c[0], inner_even=c[0];
    if constexpr (n>2) { outer_even+=c[2]; inner_even-=0.2*c[2]; }
    T outer_odd(0.0), inner_odd(0.0);
    if constexpr (n>1) { outer_odd=c[1]; inner_odd=c[1]; }
    if constexpr (n>3) { outer_odd+=c[3]; inner_odd-=c[3]; }
    inner_odd*=0.44721359549995793928;
    u[0]=outer_even-outer_odd; u[stride]=inner_even-inner_odd;
    u[2*stride]=inner_even+inner_odd; u[3*stride]=outer_even+outer_odd;
}
UNITIGER_HD constexpr int cart_mode(int x,int y,int z) {
    const int d=x+y+z;
    return d*(d+1)*(d+2)/6+(y+z)*(y+z+1)/2+z;
}
template<class T>
UNITIGER_HD inline void lobatto_planes(const T* modes_in,T (&yz)[4][16],std::size_t stride=1) {
    // Contract one degree simplex at a time, with the last axis contiguous.
    T line[4], z[10][4];
    for (int x=0;x<4;++x) for (int y=0;y<4-x;++y) {
        const int n=4-x-y, row=x*(9-x)/2+y;
        for (int k=0;k<n;++k) line[k]=modes_in[cart_mode(x,y,k)*stride];
        if (n==4) lobatto_line<4>(line,z[row]);
        else if (n==3) lobatto_line<3>(line,z[row]);
        else if (n==2) lobatto_line<2>(line,z[row]);
        else lobatto_line<1>(line,z[row]);
    }
    for (int x=0;x<4;++x) for (int k=0;k<4;++k) {
        for (int y=0;y<4-x;++y) line[y]=z[x*(9-x)/2+y][k];
        if (x==0) lobatto_line<4>(line,yz[x]+k,4);
        else if (x==1) lobatto_line<3>(line,yz[x]+k,4);
        else if (x==2) lobatto_line<2>(line,yz[x]+k,4);
        else lobatto_line<1>(line,yz[x]+k,4);
    }
}
template<int width,class Pack,class Loader>
inline void lobatto_volume_packed(const double* coefficients,std::size_t stride,
        Pack* values,Loader load) {
    alignas(64) double yz[4][16];
    lobatto_planes(coefficients,yz,stride);
    for (int q=0;q<16/width;++q) {
        Pack column[4];
        for (int i=0;i<4;++i) column[i]=load(yz[i]+q*width);
        lobatto_line<4>(column,values+q,16/width);
    }
}
template<class T>
UNITIGER_HD inline void lobatto_volume(const T* modes_in,T* values) {
    T yz[4][16],line[4];
    lobatto_planes(modes_in,yz);
    for (int jk=0;jk<16;++jk) {
        for (int x=0;x<4;++x) line[x]=yz[x][jk];
        lobatto_line<4>(line,values+jk,16);
    }
}
}

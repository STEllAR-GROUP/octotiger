// Distributed under the Boost Software License, Version 1.0.
#pragma once
#include "octotiger/unitiger/pan_dg_octree_rhs.hpp"
#include "octotiger/unitiger/pan_dg_poisson.hpp"

namespace octotiger::pan_dg {
struct ldg_octree_traces {
    const double* ghost[6]; // [potential or normal gradient][face mode][face cell]
    const double* wall[6];  // prescribed Dirichlet trace, null for homogeneous
};

UNITIGER_HD inline double octree_cell_trace(const double* field,const ldg_column& col,
        std::size_t cells,std::size_t cell,bool upper) {
    double value=field[std::size_t(col.mode[0])*cells+cell];
    for (int k=1;k<col.size;++k) {
        double term=field[std::size_t(col.mode[k])*cells+cell];
        value+=!upper && (k&1) ? -term : term;
    }
    return value;
}
struct ldg_face_location {
    std::size_t stride,face_index;
    int coordinate;
};
UNITIGER_HD inline ldg_face_location octree_ldg_location(int n,std::size_t cell,int mode,int axis) {
    const int next=(axis+1)%3,last=(axis+2)%3;
    const std::size_t area=std::size_t(n)*n, stride[3]={area,std::size_t(n),1};
    const int face=face_mode(degree(mode,next),degree(mode,last));
    return {stride[axis],area*face+(cell/stride[next]%n)*n+(cell/stride[last]%n),int(cell/stride[axis]%n)};
}
UNITIGER_HD inline double octree_ldg_exterior(const double* field,const ldg_column& col,
        const ldg_octree_traces& traces,ldg_face_location loc,int n,std::size_t cell,
        int side,int slot) {
    const bool upper=side&1;
    if (upper ? loc.coordinate+1<n : loc.coordinate>0)
        return octree_cell_trace(field,col,std::size_t(n)*n*n,
            upper ? cell+loc.stride : cell-loc.stride,!upper);
    if (traces.ghost[side])
        return traces.ghost[side][slot*face_modes*n*n+loc.face_index];
    return traces.wall[side] ? traces.wall[side][loc.face_index] : 0.0;
}
// Both physical faces prescribe phi_hat=b and g_hat.n=g_int.n+b-phi_int.
// The upper potential lift and lower gradient lift make the linear part
// self-adjoint in the Legendre mass inner product.
UNITIGER_HD inline double octree_ldg_gradient(const double* phi,const ldg_octree_traces& traces,
        int n,double inv_dx,std::size_t cell,int mode,int axis) {
    const auto col=ldg_modes(mode,axis);
    const auto loc=octree_ldg_location(n,cell,mode,axis);
    const auto cells=std::size_t(n)*n*n;
    const double lower=octree_cell_trace(phi,col,cells,cell,false)-
        octree_ldg_exterior(phi,col,traces,loc,n,cell,2*axis,0);
    double grad=ldg_interior(phi,col,cells,cell)+((col.order&1) ? -lower : lower);
    if (loc.coordinate+1==n && !traces.ghost[2*axis+1])
        grad+=octree_ldg_exterior(phi,col,traces,loc,n,cell,2*axis+1,0)-
            octree_cell_trace(phi,col,cells,cell,true);
    return (2*col.order+1)*inv_dx*grad;
}
UNITIGER_HD inline double octree_ldg_action(const double* phi,const double* g,
        const ldg_octree_traces& traces,int n,double inv_dx,std::size_t cell,int mode) {
    const auto cells=std::size_t(n)*n*n;
    double result=0;
    for (int d=0;d<3;++d) {
        const auto col=ldg_modes(mode,d);
        const auto loc=octree_ldg_location(n,cell,mode,d);
        const double lower=octree_cell_trace(phi,col,cells,cell,false)-
            octree_ldg_exterior(phi,col,traces,loc,n,cell,2*d,0);
        const double upper=octree_ldg_exterior(phi,col,traces,loc,n,cell,2*d+1,0)-
            octree_cell_trace(phi,col,cells,cell,true);
        const double* component=g+d*modes*cells;
        double div=ldg_interior(component,col,cells,cell)+upper-((col.order&1) ? -lower : lower);
        if (loc.coordinate+1<n || traces.ghost[2*d+1])
            div+=octree_ldg_exterior(component,col,traces,loc,n,cell,2*d+1,1)-
                octree_cell_trace(component,col,cells,cell,true);
        result-=(2*col.order+1)*inv_dx*div;
    }
    return result;
}
// Diagonal on conforming cells, with a Dirichlet value imposed on the
// indicated upper faces. At an upper wall the two prescribed traces turn
// the local gradient into the weak derivative -(phi, grad v). A normal
// mode j then contributes only through higher test degrees k=j+1,j+3,...
// and no neighbor receives this cell's upper potential trace.
inline double octree_ldg_inverse_diagonal(int mode,double inv_dx,unsigned upper_wall) {
    if (!upper_wall) return ldg_inverse_diagonal(mode,inv_dx);
    double diagonal=0;
    for (int d=0;d<3;++d) {
        const auto col=ldg_modes(mode,d);
        int gradient_norm=2*col.size*col.size;
        if (upper_wall&(1u<<d)) {
            gradient_norm=0;
            for (int k=col.order+1;k<col.size;k+=2) gradient_norm+=4*(2*k+1);
        }
        diagonal+=(2*col.order+1)*inv_dx*(2+inv_dx*gradient_norm);
    }
    return 1/diagonal;
}
void octree_ldg_gradient_cuda(const double*,const ldg_octree_traces&,int,double,double*);
void octree_ldg_action_cuda(const double*,const double*,const ldg_octree_traces&,int,double,double*);
}

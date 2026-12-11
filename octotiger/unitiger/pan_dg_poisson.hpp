// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/pan_dg_numerics.hpp"
#include <cstddef>
#include <memory>

namespace octotiger::pan_dg {

// In one direction each pair of tangential degrees defines a 1D Legendre
// expansion of length 1..4. Different tangential degrees are orthogonal.
struct ldg_column {
    int size, order, mode[4];
};

UNITIGER_HD constexpr ldg_column ldg_modes(int m, int axis) {
    int d[3] = {degree(m,0),degree(m,1),degree(m,2)};
    ldg_column column{4-d[(axis+1)%3]-d[(axis+2)%3],d[axis],{}};
    for (int k=0; k<column.size; ++k) {
        d[axis]=k;
        const int total=d[0]+d[1]+d[2], row=total-d[0];
        column.mode[k]=total*(total+1)*(total+2)/6 + row*(row+1)/2+d[2];
    }
    return column;
}

UNITIGER_HD inline std::size_t ldg_neighbor(int n, std::size_t cell, int axis, bool forward) {
    const std::size_t stride=axis==0 ? std::size_t(n)*n : (axis==1 ? n : 1);
    const int coordinate=int(cell/stride%n);
    if (forward) return coordinate+1==n ? cell-(n-1)*stride : cell+stride;
    return coordinate==0 ? cell+(n-1)*stride : cell-stride;
}

// Traces in (3.10) use C12=(1/2,1/2,1/2), C11=1. For a face
// between L and R, phi_hat=phi_L and g_hat.n=g_R.n+(phi_R-phi_L).
// The derivative of P_k contributes 2(2j+1)/dx to each lower mode j
// of opposite parity. The remaining term lifts the face jump.
UNITIGER_HD inline double ldg_jump(const double* field, const ldg_column& column,
        std::size_t cells, std::size_t left, std::size_t right) {
    double jump=0;
    for (int k=0; k<column.size; ++k) {
        const auto offset=std::size_t(column.mode[k])*cells;
        const double r=field[offset+right];
        jump+=((k&1) ? -r : r)-field[offset+left];
    }
    return jump;
}
UNITIGER_HD inline double ldg_interior(const double* field, const ldg_column& column,
        std::size_t cells, std::size_t cell) {
    double derivative=0;
    for (int k=column.order+1; k<column.size; k+=2)
        derivative+=field[std::size_t(column.mode[k])*cells+cell];
    return 2*derivative;
}
UNITIGER_HD inline double ldg_gradient(const double* phi,int n,double inv_dx,
        std::size_t cell,int mode,int axis) {
    const auto column=ldg_modes(mode,axis);
    const auto cells=std::size_t(n)*n*n;
    const double jump=ldg_jump(phi,column,cells,ldg_neighbor(n,cell,axis,false),cell);
    return (2*column.order+1)*inv_dx*(ldg_interior(phi,column,cells,cell)
                                      +((column.order&1) ? -jump : jump));
}
UNITIGER_HD inline double ldg_negative_laplacian_axis(const double* phi,const double* gradient_axis,
        int n,double inv_dx,std::size_t cell,int mode,int axis) {
    const auto column=ldg_modes(mode,axis);
    const auto cells=std::size_t(n)*n*n;
    const auto lower=ldg_neighbor(n,cell,axis,false), upper=ldg_neighbor(n,cell,axis,true);
    const double lower_penalty=ldg_jump(phi,column,cells,lower,cell);
    return -(2*column.order+1)*inv_dx*(ldg_interior(gradient_axis,column,cells,cell)
        +ldg_jump(gradient_axis,column,cells,cell,upper)+ldg_jump(phi,column,cells,cell,upper)
        -((column.order&1) ? -lower_penalty : lower_penalty));
}

UNITIGER_HD constexpr double ldg_inverse_diagonal(int mode,double inv_dx) {
    double diagonal=0;
    for (int d=0; d<3; ++d) {
        const auto column=ldg_modes(mode,d);
        diagonal+=2*(2*column.order+1)*inv_dx*(column.size*column.size*inv_dx+1);
    }
    return 1/diagonal;
}

// Periodic, uniform mesh. All scalar arrays are mode-major: m*n^3+cell.
// solve() removes the spatial mean of the source and fixes mean(phi)=0.
// grad, when requested, points to three consecutive modal scalar arrays.
// rhs, phi and grad must be distinct. The instance reuses its CG workspace.
class periodic_poisson {
public:
    periodic_poisson(int n,double dx);
    void solve(const double* rhs,double* phi,double* grad=nullptr);
private:
    void apply(const double* phi,double* output);
    void gradient(const double* phi,double* output,int axis) const;
    int n_;
    std::size_t cells_;
    double inv_dx_;
    double inverse_diagonal_[modes];
    std::unique_ptr<double[]> workspace_;
};

} // namespace octotiger::pan_dg

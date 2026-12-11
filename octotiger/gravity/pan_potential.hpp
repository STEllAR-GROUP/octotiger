// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/pan_dg_numerics.hpp"
#include <cstddef>

namespace octotiger::pan_dg {
namespace potential_detail {
// Invert the five cell-average functionals on P4 in one dimension. The
// coefficients refer to Legendre polynomials on the central cell [-1,1].
UNITIGER_HD inline void decompose(const double* center, int stride, int order, double* coeff) {
    coeff[0] = center[0];
    if (order == 0) return;
    const double inner = center[stride] - center[-stride];
    const double outer = center[2*stride] - center[-2*stride];
    coeff[1] = (82*inner - 11*outer) / 240;
    if (order < 2) return;
    const double curvature = (center[stride]-center[0]) + (center[-stride]-center[0]);
    const double wide = (center[2*stride]-center[0]) + (center[-2*stride]-center[0]);
    coeff[2] = (40*curvature - 3*wide) / 336;
    if (order >= 3) coeff[3] = (outer - 2*inner) / 240;
    if (order == 4) coeff[4] = (wide - 4*curvature) / 1680;
}

// Complete P3/P4 in Pan's total-degree, descending-x, descending-y order.
UNITIGER_HD constexpr int mode(int a,int b,int c) {
    const int t=a+b+c, r=b+c;
    return t*(t+1)*(t+2)/6 + r*(r+1)/2 + c;
}
}

// Recover P3 phi and grad(phi) from the volume-average multigrid solution.
// A quartic reconstruction gives cubic derivatives; projecting phi itself
// keeps its mean exactly and drops degree four. The five-cell stencils read
// two layers of the native k-fast H&M stage halo, including edges/corners.
UNITIGER_HD inline void reconstruct_potential(const double* center, int stride, double dx,
        double* phi, double* g, std::size_t cells) {
    using namespace potential_detail;
    const int order = g ? 4 : 3;
    double yz[15][5], poly[35];
    for (int i=-2; i<=2; ++i) {
        double z[25];
        for (int j=-2; j<=2; ++j)
            decompose(center + (i*stride+j)*stride,1,order,z+5*(j+2));
        for (int c=0; c<=order; ++c) {
            double coeff[5];
            decompose(z+10+c,5,order-c,coeff);
            for (int b=0; b+c<=order; ++b)
                yz[(b+c)*(b+c+1)/2+c][i+2]=coeff[b];
        }
    }
    for (int c=0; c<=order; ++c) for (int b=0; b+c<=order; ++b) {
        double coeff[5];
        decompose(yz[(b+c)*(b+c+1)/2+c]+2,1,order-b-c,coeff);
        for (int a=0; a+b+c<=order; ++a)
            poly[mode(a,b,c)]=coeff[a];
    }
    for (int m=0; m<modes; ++m) phi[m*cells]=poly[m];
    if (!g) return;
    for (int m=0; m<modes; ++m) {
        int exponent[3]={degree(m,0),degree(m,1),degree(m,2)};
        const int total=exponent[0]+exponent[1]+exponent[2];
        for (int d=0; d<3; ++d) {
            // P'_k contains (2j+1)P_j for j=k-1,k-3,... .
            const int j=exponent[d]++;
            double derivative=poly[mode(exponent[0],exponent[1],exponent[2])];
            if (total+3<=4) {
                exponent[d]+=2;
                derivative+=poly[mode(exponent[0],exponent[1],exponent[2])];
            }
            exponent[d]=j;
            g[(d*modes+m)*cells]=(2*(2*j+1)/dx)*derivative;
        }
    }
}

} // namespace octotiger::pan_dg

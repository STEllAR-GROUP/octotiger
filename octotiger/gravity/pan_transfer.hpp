// Distributed under the Boost Software License, Version 1.0.
#pragma once
#include "octotiger/unitiger/pan_dg_numerics.hpp"
#include <array>
#include <cstddef>

namespace octotiger::pan_dg {
// Legendre coefficients of P_j((x+s)/2) on a child reference interval.
UNITIGER_HD constexpr double half_legendre(int j, int k, int s) {
    constexpr double plus[4][4] = {
        {1,0,0,0}, {0.5,0.5,0,0}, {0,0.75,0.25,0}, {-0.125,0.375,0.625,0.125}};
    return plus[j][k] * ((j-k)%2 ? s : 1);
}

constexpr int transfer_entries() {
    int n=0;
    for (int p=0;p<modes;++p) for (int c=0;c<modes;++c) {
        double w=1;
        for (int d=0;d<3;++d) w*=half_legendre(degree(p,d),degree(c,d),1);
        if (w!=0) ++n;
    }
    return n;
}

struct dyadic_transfer {
    struct entry { unsigned char parent, child; double prolong, restrict_weight; };
    std::array<std::array<entry,transfer_entries()>,8> rows{};
    constexpr dyadic_transfer() {
        for (int oct=0;oct<8;++oct) {
            int count=0;
            for (int p=0;p<modes;++p) for (int c=0;c<modes;++c) {
                double w=1;
                for (int d=0;d<3;++d)
                    w*=half_legendre(degree(p,d),degree(c,d),((oct>>d)&1)*2-1);
                if (w!=0) rows[oct][count++]={static_cast<unsigned char>(p),
                    static_cast<unsigned char>(c),w,0.125*w*inv_mass(p)/inv_mass(c)};
            }
        }
    }
};
inline constexpr dyadic_transfer subcells{};

// Field-major coefficients with arbitrary cell strides. Restriction adds the
// L2 projection from one octant to a parent initialized by the caller.
template<bool refine>
inline void transfer_cell(int oct,const double* from,std::size_t from_stride,
        double* to,std::size_t to_stride) {
    for (int i=0;i<transfer_entries();++i) {
        const auto& e=subcells.rows[oct][i];
        if constexpr (refine) to[e.child*to_stride]+=e.prolong*from[e.parent*from_stride];
        else to[e.parent*to_stride]+=e.restrict_weight*from[e.child*from_stride];
    }
}
}

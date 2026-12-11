// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/pan_nodes.hpp"
#include "octotiger/unitiger/pan_linear.hpp"
#include <array>
#include <cmath>
#include <stdexcept>
#if __has_include(<experimental/simd>) && !defined(OCTOTIGER_PAN_FORCE_SCALAR)
#include <experimental/simd>
#endif

namespace {
using namespace octotiger::pan_dg;
void close(double a,double b) {
    if (!(std::abs(a-b)<=3e-14)) throw std::runtime_error("Incorrect P3 transform or limiting result");
}

void reconstruction() {
    for (int mode=0;mode<modes;++mode) {
        double coefficient[modes]{},values[64];
        coefficient[mode]=1;
        lobatto_volume(coefficient,values);
        for (int i=0;i<4;++i) for (int j=0;j<4;++j) for (int k=0;k<4;++k)
            close(values[(i*4+j)*4+k],basis(mode,node(i,node_rule::lobatto),
                node(j,node_rule::lobatto),node(k,node_rule::lobatto)));
    }
    // The production transform takes modes of one cell in a strided field
    // and packs consecutive quadrature nodes into the same SIMD register.
    constexpr int cells=3, cell=1;
    double data[modes*cells]{},values[64];
    for (int m=0;m<modes;++m) data[m*cells+cell]=(m%3-1)/(m+1.0);
#if __has_include(<experimental/simd>) && !defined(OCTOTIGER_PAN_FORCE_SCALAR)
    namespace sx=std::experimental;
    constexpr int width=sx::native_simd<double>::size()>=8 ? 8 :
        sx::native_simd<double>::size()>=4 ? 4 : sx::native_simd<double>::size()>=2 ? 2 : 1;
    using pack=sx::fixed_size_simd<double,width>;
    pack result[64/width];
    lobatto_volume_packed<width>(data+cell,cells,result,
        [](const double* v) { return pack(v,sx::element_aligned); });
    for (int q=0;q<64/width;++q) result[q].copy_to(values+q*width,sx::element_aligned);
#else
    lobatto_volume_packed<1>(data+cell,cells,values,[](const double* v) { return *v; });
#endif
    for (int q=0;q<64;++q) {
        double expected=0;
        const auto rule=node_rule::lobatto;
        for (int m=0;m<modes;++m) expected+=data[m*cells+cell]*
            basis(m,node(q/16,rule),node(q/4%4,rule),node(q%4,rule));
        close(values[q],expected);
    }
    for (auto rule:{node_rule::legendre,node_rule::lobatto}) for (int m=0;m<4;++m) {
        double mass=0;
        for (int i=0;i<4;++i) {
            const double v=legendre(m,node(i,rule));
            mass+=0.5*weight(i,rule)*v*v;
        }
        const double expected=rule==node_rule::lobatto && m==3 ? 1./3 : 1./(2*m+1);
        close(mass,expected);
    }
}

void limiter() {
    constexpr int n=3,cells=n*n*n,center=13;
    std::array<double,fields*modes*cells> u{};
    for (int c=0;c<cells;++c) {
        u[c]=c==center ? 2 : 1;
        u[4*modes*cells+c]=3;
    }
    u[center+4*cells]=-0.125; // A resolved quadratic density maximum.
    const auto before=u;
    limit_linear_periodic(u.data(),n,5./3,1);
    if (u!=before) throw std::runtime_error("A quadratic tripped the modal indicator");
    u[center+10*cells]=1; // A flagged cubic in the same cell.
    u[center+cells]=0.2;
    limit_linear_periodic(u.data(),n,5./3,1);
    for (int m=1;m<modes;++m) close(u[m*cells+center],0);
    for (int f=0;f<fields;++f) for (int c=0;c<cells;++c)
        close(u[f*modes*cells+c],before[f*modes*cells+c]);
}
}

int main() { reconstruction(); limiter(); }

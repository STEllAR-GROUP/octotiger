// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/common_kernel/quartic_terms.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace q = octotiger::fmm::quartic;
using vec = std::array<double,3>;

double dot(vec a, vec b) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

// Closed potential through degree four, independent of Cartesian derivative tables.
double analytic(vec r, vec offset, double mass) {
    const double inv = 1/std::sqrt(dot(r,r));
    const double a = dot(r,offset)*inv*inv, b = dot(offset,offset)*inv*inv;
    return -mass*inv*(1-a + (3*a*a-b)/2 - (5*a*a*a-3*a*b)/2
        + (35*a*a*a*a-30*a*a*b+3*b*b)/8);
}

int main() {
    const vec center{0.07,-0.11,0.14}, parent{-.23,.06,.17}, r{1.1,-1.6,1.3};
    const vec target_offset{.08,.15,-.12};
    // Signed sources also exercise the density-derivative solve's nonzero dipole.
    const vec points[] = {{.32,-.24,.51},{-.12,.27,.19},{.17,.34,-.31}};
    const double masses[] = {1.2,-.37,.8};
    double raw[20]{}, parent_raw[20]{}, child[25], parent_moments[25], fourth[9]{};
    double reference = 0;
    for (int i=0; i<3; ++i) {
        vec x, xp, offset;
        for (int d=0; d<3; ++d) {
            x[d]=points[i][d]-center[d]; xp[d]=points[i][d]-parent[d];
            offset[d]=target_offset[d]-xp[d];
        }
        int c=0;
        for (int n=0; n<=3; ++n)
            for (int a=n; a>=0; --a)
                for (int z=0; z<=n-a; ++z,++c) {
                    const int b=n-a-z;
                    raw[c]+=masses[i]*std::pow(x[0],a)*std::pow(x[1],b)*std::pow(x[2],z);
                    parent_raw[c]+=masses[i]*std::pow(xp[0],a)*std::pow(xp[1],b)*std::pow(xp[2],z);
                }
        double contribution[9];
        q::translate_source<true>(contribution,masses+i,x[0],x[1],x[2]);
        for(int j=0;j<9;++j) fourth[j]+=contribution[j];
        reference+=analytic(r,offset,masses[i]);
    }
    q::pack_lower(child,[&](int i){return raw[i];});
    q::pack_lower(parent_moments,[&](int i){return parent_raw[i];});
    for(int j=0;j<9;++j) child[16+j]=fourth[j];
    q::translate_source<false>(parent_moments+16,child,center[0]-parent[0],center[1]-parent[1],center[2]-parent[2]);
    double local[29]{}, correction[3]{};
    q::interact<false,false,false>(local,correction,parent_moments,parent_moments,
        r[0],r[1],r[2],1/std::sqrt(dot(r,r)));
    double value=0; int c=0;
    constexpr double fac[]={1,1,2,6};
    for(int n=0;n<=3;++n)
        for(int a=n;a>=0;--a)
            for(int z=0;z<=n-a;++z,++c) {
                const int b=n-a-z;
                value+=local[c]*std::pow(target_offset[0],a)*std::pow(target_offset[1],b)
                    *std::pow(target_offset[2],z)/(fac[a]*fac[b]*fac[z]);
            }
    double shifted[20]{};
    q::translate_local(shifted,local+20,target_offset[0],target_offset[1],target_offset[2]);
    const double residual=std::abs(value+shifted[0]-reference);
    std::cout << "Quartic translated potential error " << residual << '\n';
    return residual < 2e-14 ? 0 : 1;
}

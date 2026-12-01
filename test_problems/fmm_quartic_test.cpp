// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/common_kernel/quartic_terms.hpp"

#include <array>
#include <cmath>
#include <complex>
#include <iostream>
#include <algorithm>

namespace q = octotiger::fmm::quartic;
using vec = std::array<double,3>;

template<class A, class B>
auto dot(const A& a, const B& b) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

// Closed potential through the requested degree, independent of Cartesian derivative tables.
template<int Degree, class T>
T analytic(const std::array<T,3>& r, vec offset, double mass) {
    const T inv = T(1)/std::sqrt(dot(r,r));
    const T a = dot(r,offset)*inv*inv, b = dot(offset,offset)*inv*inv;
    return -mass*inv*(1.0-a + (3.0*a*a-b)/2.0 - (5.0*a*a*a-3.0*a*b)/2.0
        + (35.0*a*a*a*a-30.0*a*a*b+3.0*b*b)/8.0
        - (Degree==5 ? a*(63.0*a*a*a*a-70.0*a*a*b+15.0*b*b)/8.0 : T(0)));
}

double lower_potential(const double* coefficients, vec offset) {
    double value=0; int c=0;
    constexpr double fac[]={1,1,2,6};
    for(int n=0;n<=3;++n)
        for(int a=n;a>=0;--a)
            for(int z=0;z<=n-a;++z,++c) {
                const int b=n-a-z;
                value+=coefficients[c]*std::pow(offset[0],a)*std::pow(offset[1],b)
                    *std::pow(offset[2],z)/(fac[a]*fac[b]*fac[z]);
            }
    return value;
}

template<int Degree>
bool check_translation() {
    constexpr int count=(Degree+1)*(Degree+1), extra=count-16;
    const vec center{0.07,-0.11,0.14}, parent{-.23,.06,.17}, r{1.1,-1.6,1.3};
    const vec target_offset{.08,.15,-.12};
    // Signed sources also exercise the density-derivative solve's nonzero dipole.
    const vec points[] = {{.32,-.24,.51},{-.12,.27,.19},{.17,.34,-.31}};
    const double masses[] = {1.2,-.37,.8};
    double raw[20]{}, parent_raw[20]{}, child[count], parent_moments[count], higher[extra]{};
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
        double contribution[extra];
        q::translate_source<Degree,true>(contribution,masses+i,x[0],x[1],x[2]);
        for(int j=0;j<extra;++j) higher[j]+=contribution[j];
        reference+=analytic<Degree>(r,offset,masses[i]);
    }
    q::pack_lower(child,[&](int i){return raw[i];});
    q::pack_lower(parent_moments,[&](int i){return parent_raw[i];});
    for(int j=0;j<extra;++j) child[16+j]=higher[j];
    q::translate_source<Degree,false>(parent_moments+16,child,center[0]-parent[0],center[1]-parent[1],center[2]-parent[2]);
    double local[count+4]{}, correction[3]{};
    q::interact<Degree,false,false,false>(local,correction,parent_moments,parent_moments,
        r[0],r[1],r[2],1/std::sqrt(dot(r,r)));
    const double value = lower_potential(local,target_offset);
    double shifted[20]{};
    q::translate_local<Degree>(shifted,local+20,target_offset[0],target_offset[1],target_offset[2]);
    const double residual=std::abs(value+shifted[0]-reference);
    std::cout << "Degree " << Degree << " translated potential error " << residual << '\n';
    // Shift the higher homogeneous polynomials in two stages. At degree five
    // the intermediate fourth derivatives must include the fifth-rank term.
    const vec first{0.13,-0.21,0.09};
    vec second;
    for (int axis=0; axis<3; ++axis) second[axis]=target_offset[axis]-first[axis];
    std::array<double,extra> intermediate;
    std::copy_n(local+20,extra,intermediate.begin());
    double lower[20]{}, upper_shift[20]{};
    q::translate_local<Degree>(lower,intermediate.data(),first[0],first[1],first[2],intermediate.data());
    q::translate_local<Degree>(upper_shift,intermediate.data(),second[0],second[1],second[2]);
    const double composition_error=std::abs(lower_potential(lower,second)+upper_shift[0]-shifted[0]);
    std::cout << "Degree " << Degree << " two-stage shift error " << composition_error << '\n';
    // Differentiate the closed potential with respect to target position. This
    // independently checks the sign of the odd source moment and its correction.
    double leaf[4]{}, delta[3]{};
    q::interact<Degree,true,false,true>(leaf,delta,parent_moments,parent_moments,
        r[0],r[1],r[2],1/std::sqrt(dot(r,r)));
    double gradient_error=0;
    for (int axis=0; axis<3; ++axis) {
        constexpr double step=1e-20;
        std::array<std::complex<double>,3> shifted_r{r[0],r[1],r[2]};
        shifted_r[axis].imag(step);
        double gradient=0;
        for (int j=0; j<3; ++j) {
            vec offset;
            for (int k=0; k<3; ++k) offset[k]=parent[k]-points[j][k];
            gradient+=std::imag(analytic<Degree>(shifted_r,offset,masses[j]))/step;
        }
        gradient_error=std::max(gradient_error,std::abs(leaf[1+axis]+delta[axis]-gradient));
    }
    std::cout << "Degree " << Degree << " corrected gradient error " << gradient_error << '\n';
    return std::max({residual,composition_error,gradient_error}) < 2e-14;
}

int main() {
    return check_translation<4>() && check_translation<5>() ? 0 : 1;
}

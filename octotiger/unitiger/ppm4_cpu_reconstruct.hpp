// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/ppm4_block.hpp"
#if defined(OCTOTIGER_HAVE_KOKKOS) && !defined(OCTOTIGER_HAVE_STD_EXPERIMENTAL_SIMD)
#include "octotiger/unitiger/ppm4_kokkos_simd.hpp"
#include "octotiger/unitiger/ppm4_simd.hpp"
#endif

namespace octotiger::ppm4::candidate {

#if __has_include(<experimental/simd>) || (defined(OCTOTIGER_HAVE_KOKKOS) && !defined(OCTOTIGER_HAVE_STD_EXPERIMENTAL_SIMD))
// Each lane holds a different primitive field from one cell. The fields
// are contiguous in both the primitive cache and the face trace arrays.
template<class field_pack>
inline field_pack select(typename unitiger_eos::lanes<field_pack>::mask mask,field_pack yes,field_pack no) {
    return unitiger_eos::lanes<field_pack>::choose(mask,yes,no);
}

template<class field_pack>
inline field_pack edge(field_pack a,field_pack b,field_pack c,field_pack d) {
    const field_pack mid=.5*(b+c),high=mid+((b-a)-(d-c))/12.;
    const auto monotone=(high-b)*(c-high)>=0.;
    if (all_of(monotone)) return high;
    const field_pack curv=6.*(mid-high),bl=(a-b)+(c-b),cr=(b-c)+(d-c);
    const auto smooth=(curv*bl>0.) & (curv*cr>0.);
    const field_pack bound=1.25*min(abs(bl),abs(cr));
    const field_pack correction=copysign(min(abs(curv),bound)/6.,curv);
    return select(monotone,high,select(smooth,mid-correction,mid));
}

template<class field_pack>
inline void limit_fields(field_pack a,field_pack b,field_pack c,field_pack d,field_pack e,
        field_pack& left,field_pack& right) {
    const auto lm=c-left,rp=right-c,dl=c-b,dr=d-c;
    const auto al=abs(dl),ar=abs(dr);
    const auto ext=(lm*rp<=0.) | (dl*dr<=0.) | (min(al,ar)<=1.e-6*max(al,ar));
    const auto limited_l=select(abs(lm)>=2.*abs(rp),c-2.*rp,left);
    const auto limited_r=select(abs(rp)>=2.*abs(lm),c+2.*lm,right);
    if (none_of(ext)) {left=limited_l;right=limited_r;return;}
    const auto curv=6.*((left-c)+(right-c)),ac=abs(curv);
    const auto cl=(a-b)+(c-b),cc=dr-dl,cr=(c-d)+(e-d);
    const auto magnitude=max(max(abs(a),abs(b)),
        max(abs(c),max(abs(d),abs(e))));
    const auto smooth=(curv*cl>0.) & (curv*cc>0.) & (curv*cr>0.) & (ac>1.e-12*magnitude);
    const auto bound=1.25*min(abs(cl),min(abs(cc),abs(cr)));
    const auto keep=smooth & (bound>=(1.-1.e-12)*ac);
    const auto rescale=ext & smooth & !keep;
    field_pack scale(0.);
    if (any_of(rescale)) {
        scale=select(rescale,bound/select(rescale,ac,field_pack(1.)),field_pack(0.));
    }
    left=select(ext,select(keep,left,c-scale*lm),limited_l);
    right=select(ext,select(keep,right,c+scale*rp),limited_r);
}
#endif

template<class field_pack>
inline void reconstruct(const double* a,const double* b,const double* c,const double* d,
        const double* e,const double* g,int nq,double* saved,bool reuse,bool save,
        double* left,double* right) {
    int f=0;
#if __has_include(<experimental/simd>) || (defined(OCTOTIGER_HAVE_KOKKOS) && !defined(OCTOTIGER_HAVE_STD_EXPERIMENTAL_SIMD))
    constexpr auto layout=simd::aligned;
    if constexpr (!std::is_void_v<field_pack>) for (;f+int(field_pack::size())<=nq;f+=field_pack::size()) {
        const auto v0=simd::load<field_pack>(a+f),v1=simd::load<field_pack>(b+f),v2=simd::load<field_pack>(c+f);
        const auto v3=simd::load<field_pack>(d+f),v4=simd::load<field_pack>(e+f),v5=simd::load<field_pack>(g+f);
        field_pack mid=edge(v1,v2,v3,v4),l=mid,r=mid,hi=edge(v2,v3,v4,v5);
        if (reuse) l=simd::load<field_pack>(saved+f);
        else {
            auto lo=edge(v0,v1,v2,v3);
            limit_fields(v0,v1,v2,v3,v4,lo,l);
        }
        limit_fields(v1,v2,v3,v4,v5,r,hi);
        if (save) hi.copy_to(saved+f,layout);
        l.copy_to(left+f,layout); r.copy_to(right+f,layout);
    }
#endif
    for (;f<nq;++f) {
        const double mid=face(b[f],c[f],d[f],e[f]);
        double l=mid,r=mid,hi=face(c[f],d[f],e[f],g[f]);
        if (reuse) l=saved[f];
        else {
            double lo=face(a[f],b[f],c[f],d[f]);
            limit(a[f],b[f],c[f],d[f],e[f],lo,l);
        }
        limit(b[f],c[f],d[f],e[f],g[f],r,hi);
        if (save) saved[f]=hi;
        left[f]=l;right[f]=r;
    }
}

} // namespace octotiger::ppm4::candidate

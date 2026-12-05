// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/ppm4_simd.hpp"

namespace octotiger::ppm4::simd {

// Keep two independent four-double vectors live through one HLLC solve.
// A single eight-lane std::simd can instead become a ZMM register on AVX-512.
template<class Half>
struct register_pair {
    Half low, high;
    register_pair() = default;
    register_pair(typename Half::value_type x) : low(x), high(x) {}
    register_pair(Half lo, Half hi) : low(lo), high(hi) {}
    register_pair(const double* p, std::experimental::element_aligned_tag tag)
        : low(p,tag), high(p+4,tag) {}
    static constexpr std::size_t size() { return 8; }
    auto operator[](std::size_t i) { return i<4 ? low[i] : high[i-4]; }
    auto operator[](std::size_t i) const { return i<4 ? low[i] : high[i-4]; }
    void copy_to(double* p, std::experimental::element_aligned_tag tag) const {
        low.copy_to(p,tag);
        high.copy_to(p+4,tag);
    }
};

using pair8 = register_pair<pack4>;
using pair_mask = register_pair<pack4::mask_type>;

inline pair8 operator+(const pair8& a,const pair8& b) { return {a.low+b.low,a.high+b.high}; }
inline pair8 operator-(const pair8& a,const pair8& b) { return {a.low-b.low,a.high-b.high}; }
inline pair8 operator-(const pair8& a) { return {-a.low,-a.high}; }
inline pair8 operator*(const pair8& a,const pair8& b) { return {a.low*b.low,a.high*b.high}; }
inline pair8 operator/(const pair8& a,const pair8& b) { return {a.low/b.low,a.high/b.high}; }
inline pair8& operator+=(pair8& a,const pair8& b) { a.low+=b.low; a.high+=b.high; return a; }
inline pair8& operator*=(pair8& a,const pair8& b) { a.low*=b.low; a.high*=b.high; return a; }
inline pair_mask operator<(const pair8& a,const pair8& b) { return {a.low<b.low,a.high<b.high}; }
inline pair_mask operator<=(const pair8& a,const pair8& b) { return {a.low<=b.low,a.high<=b.high}; }
inline pair_mask operator>(const pair8& a,const pair8& b) { return b<a; }
inline pair_mask operator>=(const pair8& a,const pair8& b) { return b<=a; }
inline pair_mask operator==(const pair8& a,const pair8& b) { return {a.low==b.low,a.high==b.high}; }
inline pair_mask operator!=(const pair8& a,const pair8& b) { return {a.low!=b.low,a.high!=b.high}; }
inline pair_mask operator!(const pair_mask& a) { return {!a.low,!a.high}; }
inline pair_mask operator&(const pair_mask& a,const pair_mask& b) { return {a.low&b.low,a.high&b.high}; }
inline pair_mask operator|(const pair_mask& a,const pair_mask& b) { return {a.low|b.low,a.high|b.high}; }
inline pair_mask operator&&(const pair_mask& a,const pair_mask& b) { return a&b; }
inline pair_mask operator||(const pair_mask& a,const pair_mask& b) { return a|b; }
inline pair_mask& operator&=(pair_mask& a,const pair_mask& b) { a.low&=b.low; a.high&=b.high; return a; }
inline bool any_of(const pair_mask& a) { return any_of(a.low) || any_of(a.high); }
inline pair_mask isfinite(const pair8& a) { return {isfinite(a.low),isfinite(a.high)}; }
inline pair8 abs(const pair8& a) { return {abs(a.low),abs(a.high)}; }
inline pair8 sqrt(const pair8& a) { return {sqrt(a.low),sqrt(a.high)}; }
inline pair8 cbrt(const pair8& a) { return {cbrt(a.low),cbrt(a.high)}; }
inline pair8 asinh(const pair8& a) { return {asinh(a.low),asinh(a.high)}; }
inline pair8 pow(const pair8& a,double x) { return {pow(a.low,x),pow(a.high,x)}; }
inline pair8 min(const pair8& a,const pair8& b) { return {min(a.low,b.low),min(a.high,b.high)}; }
inline pair8 max(const pair8& a,const pair8& b) { return {max(a.low,b.low),max(a.high,b.high)}; }
}

namespace unitiger_eos {
template<>
struct lanes<octotiger::ppm4::simd::pair8> {
    using pack = octotiger::ppm4::simd::pair8;
    using mask = octotiger::ppm4::simd::pair_mask;
    static bool all(const mask& m) { return all_of(m.low) && all_of(m.high); }
    static pack choose(const mask& m,const pack& yes,pack no) {
        std::experimental::where(m.low,no.low)=yes.low;
        std::experimental::where(m.high,no.high)=yes.high;
        return no;
    }
};
}

namespace octotiger::ppm4::simd {
template<bool ideal,class Phys>
inline unsigned hllc_pair(const double* left,const double* right,int nf,int dim,
        const std::array<std::array<double,8>,3>& position,const std::array<double,8>& frame,
        double* flux,std::array<double,8>& speed) {
    return hllc_chunk<ideal,Phys,pair8>(left,right,nf,dim,position,frame,flux,speed);
}
}

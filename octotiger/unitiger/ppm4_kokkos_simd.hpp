// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/common_kernel/kokkos_simd.hpp"
#include "octotiger/unitiger/eos_thermo.hpp"
#include <array>
#include <limits>

// The Kokkos simd-math revision used by the legacy hydro kernel provides
// <, ==, logical masks, choose and storage views. Adapt these to the same
// finite-volume and EOS expressions used by the other PPM4 implementations.
namespace octotiger::ppm4::kokkos {
template<class Native> struct number_of {using type=Native;};
template<class T,class Abi> struct number_of<::SIMD_NAMESPACE::simd_mask<T,Abi>> {
    using type=::SIMD_NAMESPACE::simd<T,Abi>;
};
template<class Native,int Registers>
struct pack {
    using value_type=typename Native::value_type;
    using number=typename number_of<Native>::type;
    std::array<Native,Registers> data;
    static constexpr int width=number::size();
    static constexpr int size() {return Registers*width;}
    pack()=default;
    pack(value_type x) {data.fill(Native(x));}
    template<class Tag>
    pack(const double* p,Tag) {
        for(int r=0;r<Registers;++r) data[r]=Native(p+r*width,::SIMD_NAMESPACE::element_aligned_tag{});
    }
    template<class Tag>
    void copy_to(double* p,Tag) const {
        for(int r=0;r<Registers;++r) data[r].copy_to(p+r*width,::SIMD_NAMESPACE::element_aligned_tag{});
    }
    value_type get(int i) const {
        if constexpr(std::is_same_v<value_type,bool>) {
            typename number::storage_type lanes(::SIMD_NAMESPACE::choose(data[i/width],number(1.),number(0.)));
            return lanes[i%width]!=0.;
        } else {
            typename Native::storage_type lanes(data[i/width]);
            return lanes[i%width];
        }
    }
    void set(int i,double x) {
        typename Native::storage_type lanes(data[i/width]);
        lanes[i%width]=x;
        data[i/width]=Native(lanes);
    }
    struct reference {
        pack& p;
        int i;
        operator value_type() const {return p.get(i);}
        void operator=(double x) {p.set(i,x);}
    };
    reference operator[](int i) {return {*this,i};}
    value_type operator[](int i) const {return get(i);}
    template<class F>
    static auto generate(F op) {
        pack<decltype(op(0)),Registers> out;
        for(int r=0;r<Registers;++r) out.data[r]=op(r);
        return out;
    }
    friend pack operator+(pack a,pack b) {return generate([&](int r){return a.data[r]+b.data[r];});}
    friend pack operator-(pack a,pack b) {return generate([&](int r){return a.data[r]-b.data[r];});}
    friend pack operator-(pack a) {return generate([&](int r){return -a.data[r];});}
    friend pack operator*(pack a,pack b) {return generate([&](int r){return a.data[r]*b.data[r];});}
    friend pack operator/(pack a,pack b) {return generate([&](int r){return a.data[r]/b.data[r];});}
    friend pack& operator+=(pack& a,pack b) {return a=a+b;}
    friend pack& operator*=(pack& a,pack b) {return a=a*b;}
    friend auto operator<(pack a,pack b) {return generate([&](int r){return a.data[r]<b.data[r];});}
    friend auto operator==(pack a,pack b) {return generate([&](int r){return a.data[r]==b.data[r];});}
    friend auto operator>(pack a,pack b) {return b<a;}
    friend auto operator<=(pack a,pack b) {return (a<b)|(a==b);}
    friend auto operator>=(pack a,pack b) {return b<=a;}
    friend auto operator!=(pack a,pack b) {return !(a==b);}
    friend pack operator!(pack a) {return generate([&](int r){return !a.data[r];});}
    friend pack operator&(pack a,pack b) {return generate([&](int r){return a.data[r]&&b.data[r];});}
    friend pack operator|(pack a,pack b) {return generate([&](int r){return a.data[r]||b.data[r];});}
    friend pack operator&&(pack a,pack b) {return a&b;}
    friend pack operator||(pack a,pack b) {return a|b;}
    friend pack& operator&=(pack& a,pack b) {return a=a&b;}
    friend bool all_of(pack a) {
        for(const auto& v:a.data) if(!::SIMD_NAMESPACE::all_of(v)) return false;
        return true;
    }
    friend bool any_of(pack a) {
        for(const auto& v:a.data) if(::SIMD_NAMESPACE::any_of(v)) return true;
        return false;
    }
    friend bool none_of(pack a) {return !any_of(a);}
    friend pack sqrt(pack a) {return generate([&](int r){return simd_fallbacks::sqrt_with_serial_fallback(a.data[r]);});}
    friend pack abs(pack a) {return generate([&](int r){return simd_fallbacks::abs(a.data[r]);});}
    friend pack cbrt(pack a) {return generate([&](int r){return ::SIMD_NAMESPACE::cbrt(a.data[r]);});}
    friend pack asinh(pack a) {return generate([&](int r){return simd_fallbacks::asinh_with_serial_fallback(a.data[r]);});}
    friend pack pow(pack a,double b) {return generate([&](int r){return simd_fallbacks::pow_with_serial_fallback(a.data[r],b);});}
    friend pack copysign(pack a,pack b) {
        return generate([&](int r){return simd_fallbacks::copysign_with_serial_fallback(a.data[r],b.data[r]);});
    }
    friend pack min(pack a,pack b) {return generate([&](int r){return ::SIMD_NAMESPACE::min(a.data[r],b.data[r]);});}
    friend pack max(pack a,pack b) {return generate([&](int r){return ::SIMD_NAMESPACE::max(a.data[r],b.data[r]);});}
    friend auto isfinite(pack a) {return abs(a)<=std::numeric_limits<double>::max();}
};
using host_pack=pack<::host_simd_t,1>;
#if defined(__AVX__) && !defined(OCTOTIGER_KOKKOS_SIMD_SCALAR) && !defined(HPX_COMPUTE_DEVICE_CODE)
// Preserve the explicitly paired AVX design even in an AVX-512 executable.
using paired_pack=pack<::SIMD_NAMESPACE::simd<double,::SIMD_NAMESPACE::simd_abi::avx>,2>;
#else
using paired_pack=pack<::host_simd_t,2>;
#endif
}

namespace unitiger_eos {
template<class V,int R>
struct lanes<octotiger::ppm4::kokkos::pack<V,R>> {
    using pack=octotiger::ppm4::kokkos::pack<V,R>;
    using mask=octotiger::ppm4::kokkos::pack<typename V::mask_type,R>;
    static bool all(mask m) {return all_of(m);}
    static pack choose(mask m,pack yes,pack no) {
        return pack::generate([&](int r){return ::SIMD_NAMESPACE::choose(m.data[r],yes.data[r],no.data[r]);});
    }
};
} // namespace unitiger_eos

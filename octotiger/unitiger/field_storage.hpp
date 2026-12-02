// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include <limits>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

namespace hydro {
// std::vector normally value-initializes arithmetic elements on resize.
// Start their lifetimes without an extra write. The caller supplies the
// first physical value. Explicit fill, move and copy retain vector semantics.
template<class T>
struct field_allocator : std::allocator<T> {
    template<class U> struct rebind { using other = field_allocator<U>; };
    field_allocator() = default;
    template<class U> field_allocator(const field_allocator<U>&) noexcept {}

    template<class U>
    void construct(U* p) {
        ::new (static_cast<void*>(p)) U;
#ifndef NDEBUG
        if constexpr (std::is_floating_point_v<U>)
            *p = std::numeric_limits<U>::signaling_NaN();
        else if constexpr (std::is_integral_v<U>)
            *p = static_cast<U>(~U(0));
#endif
    }
    template<class U, class Arg, class... Args>
    void construct(U* p, Arg&& arg, Args&&... args) {
        ::new (static_cast<void*>(p)) U(std::forward<Arg>(arg),std::forward<Args>(args)...);
    }
};

template<class T>
using field_buffer = std::vector<T,field_allocator<T>>;
using field_type = field_buffer<double>;
using state_type = std::vector<field_type>;
using x_type = std::vector<field_type>;
}

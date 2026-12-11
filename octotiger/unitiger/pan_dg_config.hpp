// Distributed under the Boost Software License, Version 1.0.
#pragma once
#include "octotiger/unitiger/pan_rk.hpp"
#include <string>
#include <string_view>

namespace octotiger::pan_dg {
enum class modal_limiter { none, oe, linear };
enum class node_rule { legendre, lobatto };
enum class fv_fallback { off, automatic, always };
inline constexpr const char* integrator_names[]={"ssprk3","ssprk54","ssprk104","ader"};
inline constexpr const char* limiter_names[]={"none","oe","linear"};
inline constexpr const char* node_names[]={"legendre","lobatto"};
inline constexpr const char* fallback_names[]={"off","auto","always"};

template<class Enum,std::size_t N>
Enum parse_option(std::string_view value,const char* const (&names)[N]) {
    for (std::size_t i=0;i<N;++i) if (value==names[i]) return static_cast<Enum>(i);
    throw std::invalid_argument("Unknown Pan option value: "+std::string(value));
}

struct evolution_options {
    time_integrator integrator=time_integrator::ssprk3;
    modal_limiter limiter=modal_limiter::none;
    node_rule nodes=node_rule::legendre;
    fv_fallback fallback=fv_fallback::off;
};
}

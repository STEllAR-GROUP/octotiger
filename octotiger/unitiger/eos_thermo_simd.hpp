// Distributed under the Boost Software License, Version 1.0.
#pragma once
#include "octotiger/unitiger/eos_thermo.hpp"
#include <experimental/simd>

namespace unitiger_eos {
template<class Abi>
struct lanes<std::experimental::simd<double,Abi>> {
    using pack=std::experimental::simd<double,Abi>;
    using mask=typename pack::mask_type;
    static bool all(mask value) { return std::experimental::all_of(value); }
    static pack choose(mask condition, pack yes, pack no) {
        std::experimental::where(condition,no)=yes;
        return no;
    }
};
} // namespace unitiger_eos

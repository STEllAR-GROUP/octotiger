//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#ifdef OCTOTIGER_HAVE_VC
#include "octotiger/hydro_defs.hpp"
#endif

#include <Vc/Vc>

#include <cstdint>

#ifdef __AVX__
//using m2m_vector = typename Vc::datapar<double, Vc::datapar_abi::avx512>;
// for 8-wide (and not 16-wide) integers
//using m2m_int_vector = typename Vc::datapar<int32_t, Vc::datapar_abi::avx>;
// using m2m_int_vector = Vc::datapar<int64_t, Vc::datapar_abi::avx512>;
//#elif defined(Vc_HAVE_AVX)
#endif
#ifdef __AVX2__  // assumes AVX 2
using m2m_vector = Vc::Vector<double, Vc::VectorAbi::Avx>;
using m2m_int_vector = Vc::Vector<std::int32_t, Vc::VectorAbi::Avx>;
// using m2m_int_vector = typename Vc::datapar<int64_t, Vc::datapar_abi::avx>;
#else                         // falling back to fixed_size types
using m2m_vector = Vc::Vector<double, Vc::VectorAbi::Scalar>;
using m2m_int_vector = Vc::Vector<std::int32_t, Vc::VectorAbi::Scalar>;
#endif

#ifdef OCTOTIGER_HAVE_VC
namespace octotiger::fmm {
    // P2P processes two y rows at once. All three Vc kernels process full z vectors.
    constexpr bool valid_vc_grid_size(int width, int lanes) {
        return width % 2 == 0 && width % lanes == 0;
    }

    static_assert(valid_vc_grid_size(INX, m2m_vector::size()),
        "Vc FMM requires an even OCTOTIGER_WITH_GRIDDIM divisible by the SIMD width");
}
#endif

//#else // !HAVE_VC
//#include <vector>
//#include <cstdint>
//using m2m_vector = std::vector<double>;
//using m2m_int_vector = std::vector<std::int32_t>;
//#endif

// using multipole_v = taylor<4, m2m_vector>;
// using expansion_v = taylor<4, m2m_vector>;

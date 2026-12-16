// Distributed under the Boost Software License, Version 1.0.
// See LICENSE_1_0.txt or https://www.boost.org/LICENSE_1_0.txt.

#pragma once

// The degenerate pressure subtracts two O(x) terms to recover an O(x^5)
// result. Both initialization and evolution need the same rounded asinh.
#ifdef OCTOTIGER_HAVE_WD_MATH
extern "C" double octotiger_wd_asinh(double x);
extern "C" double octotiger_wd_pow(double x, double exponent);
#else
#include <cmath>
inline double octotiger_wd_asinh(double x) {
    return std::asinh(x);
}
inline double octotiger_wd_pow(double x, double exponent) {
    return std::pow(x, exponent);
}
#endif

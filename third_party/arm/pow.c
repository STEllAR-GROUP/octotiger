// Scalar powers for the cold white-dwarf equation of state.
// Derived from Arm optimized-routines math/{pow,pow_log_data,exp_data}.c.
// Copyright (c) 2018-2020, Arm Limited.
// SPDX-License-Identifier: MIT

#include <math.h>
#include <stdint.h>
#include <string.h>

static inline uint64_t bits(double x) {
    uint64_t u;
    memcpy(&u, &x, sizeof u);
    return u;
}

static inline double value(uint64_t u) {
    double x;
    memcpy(&x, &u, sizeof x);
    return x;
}

#include "pow_tables.h"

double octotiger_wd_pow(double x, double y) {
    // Inside this range |y log(x)| <= 700 log(2) < 512, so the scale
    // stays normal. Leave special values and the rest of the domain to libm.
    if (!(x >= 0x1p-140 && x <= 0x1p140 && y >= 0.125 && y <= 5.0))
        return pow(x, y);

    // Write x = 2^k z and reduce z about its table center. The log and its
    // residual are kept separate until after multiplication by y.
    const uint64_t delta = bits(x) - UINT64_C(0x3fe6955500000000);
    const unsigned i = (delta >> 45) & 127;
    // Sign-extend the 12-bit exponent difference without shifting a signed value.
    const double k = (int)((delta >> 52) ^ 0x800) - 0x800;
    const double z = value(bits(x) - (delta & (UINT64_C(0xfff) << 52)));
    const double r = fma(z, log_table[i][0], -1.0);
    const double t = fma(k, 0x1.62e42fefa3800p-1, log_table[i][1]);
    const double sum = t + r;
    const double a = -0.5 * r;
    const double b = a * r;
    const double hi = sum + b;
    const double lo1 = fma(k, 0x1.ef35793c76730p-45, log_table[i][2]);
    const double lo2 = (t - sum) + r;
    const double lo3 = fma(a, r, -b);
    const double lo4 = (sum - hi) + b;
    const double p1 = fma(r, 0x1.0000000000006p-1, -0x1.555555555556p-1);
    const double p2 = fma(r, -0x1.555555529a47ap-1, 0x1.999999959554ep-1);
    const double p3 = fma(r, 0x1.0002b8b263fc3p0, -0x1.2495b9b4845e9p0);
    const double lo = fma(r * b, fma(b, fma(b, p3, p2), p1), lo1 + lo2 + lo3 + lo4);
    const double logx = hi + lo;
    const double logtail = (hi - logx) + lo;
    const double e = y * logx;
    const double extra = fma(y, logtail, fma(y, logx, -e));

    // exp(e + extra) = 2^(m/128) exp(s), |s| <= ln(2)/256.
    const double bias = 0x1.8p52;
    const double rounded = fma(e, 0x1.71547652b82fep7, bias);
    const uint64_t m = bits(rounded);
    const double md = rounded - bias;
    const double reduced = fma(md, -0x1.62e42fefa0000p-8, e);
    const double s = fma(md, -0x1.cf79abc9e3b3ap-47, reduced) + extra;
    const double s2 = s * s;
    const unsigned j = m & 127;
    const double scale = value(exp_table[j][1] + (m << 45));
    const double tail = value(exp_table[j][0]);
    const double low = fma(s, 0x1.555555555543cp-3, 0x1.ffffffffffdbdp-2);
    const double high = fma(s, 0x1.1111167a4d017p-7, 0x1.55555cf172b91p-5);
    const double poly = fma(s2 * s2, high, fma(s2, low, tail + s));
    return fma(scale, poly, scale);
}

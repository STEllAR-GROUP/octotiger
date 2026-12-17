// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include "octotiger/hydro_defs.hpp"
#include "octotiger/util/vec_base_wrapper.hpp"

#include <cfloat>

// Opposite children have opposite minmod increments. Limit them together to
// preserve each parent average, leaving admissible pairs and SIMD lanes alone.
template <typename T, typename Mask, typename Coarse, typename Fine>
CUDA_GLOBAL_METHOD inline void limit_amr_hydro_pairs(
    Mask active, int nfields, Coarse coarse, Fine fine) {
    const auto half_norm2 = [](T x, T y, T z) {
        return 0.5 * (x * x + y * y + z * z);
    };
    const auto admissible = [&](int o) {
        return fine(rho_i, o) > T(0) && fine(rho_i, o) * fine(egas_i, o) >
            half_norm2(fine(sx_i, o), fine(sy_i, o), fine(sz_i, o));
    };
    for (int a = 0; a < 4; ++a) {
        const int b = 7 - a;
        const auto troubled = active && !(admissible(a) && admissible(b));
        if (skippable(troubled))
            continue;

        // Internal energy is concave in the conserved variables. Its linear
        // interpolant from the parent to the worse child gives a lower bound.
        const auto internal = [&](T rho, T energy, T sx, T sy, T sz) {
            T denominator;
            select_wrapper<T>(denominator, rho > T(0), rho, T(1));
            return energy - half_norm2(sx, sy, sz) / denominator;
        };
        const auto child_energy = [&](int o) {
            return internal(fine(rho_i, o), fine(egas_i, o),
                fine(sx_i, o), fine(sy_i, o), fine(sz_i, o));
        };
        const T mean = internal(coarse(rho_i), coarse(egas_i),
            coarse(sx_i), coarse(sy_i), coarse(sz_i));
        const auto repair = troubled && coarse(rho_i) > T(0) && mean > T(0);
        if (skippable(repair))
            continue;

        const T ea = child_energy(a), eb = child_energy(b);
        T low;
        select_wrapper<T>(low, ea < eb, ea, eb);
        const T margin = (16 * DBL_EPSILON) * coarse(egas_i);
        const auto scale = repair && mean > margin && low <= T(0) &&
            fine(rho_i, a) > T(0) && fine(rho_i, b) > T(0);
        T denominator, theta;
        select_wrapper<T>(denominator, scale, mean - low, T(1));
        select_wrapper<T>(theta, scale, (mean - margin) / denominator, T(0));

        const auto limit = [&](int f) {
            const T center = coarse(f);
            const T delta = (0.5 * theta) * (fine(f, a) - fine(f, b));
            select_wrapper<T>(fine(f, a), repair, center + delta, fine(f, a));
            select_wrapper<T>(fine(f, b), repair, center - delta, fine(f, b));
        };
        for (int f = rho_i; f <= sz_i; ++f)
            limit(f);
        for (int f = spc_i; f < nfields; ++f)
            limit(f);
    }
}

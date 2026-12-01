// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include <algorithm>
#include <cmath>

namespace unitiger_weno::detail {

// The same frozen primitive Jacobian and field scales apply to one cell
// or to independent cells in SIMD lanes. Preserve the component sum order.
template<int D, class Phys, class Mean, class Coefficients, class Vel, class T, class Accumulate>
inline void project_components(const Mean& mean, const Coefficients& q, int nf,
        const Vel& velocity, T inv_rho, T specific_kinetic, T velocity_scale,
        T inv_internal, bool dual, Accumulate&& add_indicator) {
    using std::abs;
    using std::max;
    const auto& density = q[Phys::rho_i];
    add_indicator([&](int k) { return density[k]*inv_rho; });
    for (int d = 0; d < D; ++d) {
        add_indicator([&](int k) {
            return (q[Phys::sx_i+d][k] - velocity[d]*density[k])*velocity_scale;
        });
    }
    add_indicator([&](int k) {
        auto di = q[Phys::egas_i][k] + specific_kinetic*density[k];
        for (int d = 0; d < D; ++d) di -= velocity[d]*q[Phys::sx_i+d][k];
        // In the energy branch this is exactly delta(p)/p. With dual energy
        // active pressure depends on tau and di is an independent coordinate.
        return di*inv_internal;
    });
    const auto add_specific = [&](int f) {
        const auto concentration = mean[f]*inv_rho;
        // Auxiliary concentrations use their local magnitude with a one
        // code-unit reference floor; species mass fractions use unity.
        const auto scale = f < Phys::spc_i ? inv_rho/max(T(1.0),abs(concentration)) : inv_rho;
        add_indicator([&](int k) { return (q[f][k] - concentration*density[k])*scale; });
    };
    if (dual) {
        const auto dp_over_p = Phys::fgamma_/mean[Phys::tau_i];
        add_indicator([&](int k) { return q[Phys::tau_i][k]*dp_over_p; });
    } else {
        add_specific(Phys::tau_i);
    }
    add_specific(Phys::pot_i);
    // A translation changes total angular momentum by a cross momentum.
    // Its coefficients use the shared weights, but measuring them here
    // would make the Euler flux depend on the coordinate origin.
    for (int f = Phys::spc_i; f < nf; ++f) add_specific(f);
}

} // namespace unitiger_weno::detail

// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/hydro.hpp"
#include "octotiger/unitiger/riemann.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace unitiger_riemann {

// A planar shock has equal traces across a face transverse to its propagation.
// Examine the axial cell-average jumps beside each donor of that face instead.
template<int D, class Physics>
class shock_sensor {
public:
    shock_sensor(const hydro::state_type& u, const std::array<int,D>& stride)
      : u_(u), stride_(stride), ideal_(Physics::A_ == 0.0 && Physics::IPR_RC_ == 0.0) {}

    bool operator()(int right_cell, int face_axis) const {
        if constexpr (D == 1) return false;
        return near_shock(right_cell - stride_[face_axis], face_axis) || near_shock(right_cell, face_axis);
    }

private:
    double pressure(int cell) const {
        if (ideal_) {
            // Use the same kinetic-energy sum and entropy switch as the CWENO
            // cell means, independent of which face requests this pressure.
            const double inv_rho = 1.0 / u_[Physics::rho_i][cell];
            double kinetic = 0.0;
            for (int d = 0; d < D; ++d) {
                const double m = u_[Physics::sx_i+d][cell];
                kinetic += (0.5*m)*(m*inv_rho);
            }
            const double energy = u_[Physics::egas_i][cell];
            const double internal = energy - kinetic;
            const double thermal = internal <= Physics::de_switch_1*energy ?
                std::pow(u_[Physics::tau_i][cell], Physics::fgamma_) : internal;
            const double p = (Physics::fgamma_-1.0)*thermal;
            if (p > 0.0 && std::isfinite(p) && std::isfinite(kinetic)) return p;
        }
        // The Riemann conversion includes the nonideal EOS and its wide
        // retry for ideal-gas values near the limits of double precision.
        std::vector<double> state;
        state.reserve(u_.size());
        for (const auto& field : u_) state.push_back(field[cell]);
        return detail::primitive<D,Physics>(state, 0, 0.0).pressure;
    }

    bool near_shock(int cell, int face_axis) const {
        const auto& rho = u_[Physics::rho_i];
        double center_pressure = 0.0;
        const auto strong_jump = [&](int neighbor) {
            if (center_pressure == 0.0) center_pressure = pressure(cell);
            const double other = pressure(neighbor);
            // p_high >= 2*p_low, without overflowing a pressure product.
            return std::abs(center_pressure-other) >= std::min(center_pressure, other);
        };
        for (int d = 0; d < D; ++d) {
            if (d == face_axis) continue;
            const int lower = cell - stride_[d], upper = cell + stride_[d];
            const auto& momentum = u_[Physics::sx_i+d];
            const double velocity = momentum[cell]/rho[cell];
            if ((momentum[lower]/rho[lower] > velocity && strong_jump(lower)) ||
                (velocity > momentum[upper]/rho[upper] && strong_jump(upper))) return true;
        }
        return false;
    }

    const hydro::state_type& u_;
    std::array<int,D> stride_;
    bool ideal_;
};

} // namespace unitiger_riemann

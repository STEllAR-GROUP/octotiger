#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>

#include "octotiger/unitiger/dg4_basis.hpp"
#include "octotiger/unitiger/dg4_euler.hpp"

namespace unitiger_dg4 {
namespace positivity_detail {

    inline State interpolate(State const &anchor, State const &sample, double theta) {
        State result;
        for (size_t f = 0; f < result.size(); ++f) {
            result[f] = (1. - theta) * anchor[f] + theta * sample[f];
        }
        return result;
    }

    inline State center_state(Modal const &q) {
        State center = q[0];
        for (int const m : {index(2, 0, 0), index(0, 2, 0), index(0, 0, 2)}) {
            for (size_t f = 0; f < center.size(); ++f) {
                center[f] -= .5 * q[m][f];
            }
        }
        return center;
    }

    struct Bounds
    {
        State const &anchor;
        double gamma;
        double density_floor;
        double pressure_floor;

        bool interior(State const &u) const {
            if (!(u[0] > density_floor && std::isfinite(u[0]))) {
                return false;
            }
            double const p = pressure(u, gamma);
            return p > pressure_floor && std::isfinite(p);
        }

        bool restrict_theta(State const &sample, double &theta) const {
            if (interior(sample)) {
                return true;
            }
            for (double v : sample) {
                if (!std::isfinite(v)) {
                    return false;
                }
            }
            if (theta < 1. && interior(interpolate(anchor, sample, theta))) {
                return true;
            }
            // Along a conserved-state segment density is affine and positive
            // internal energy is a convex-set constraint. Bisect only bad samples.
            double lo = 0.;
            double hi = theta;
            for (int iteration = 0; iteration < 53; ++iteration) {
                double const mid = .5 * (lo + hi);
                if (interior(interpolate(anchor, sample, mid))) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            theta = lo;
            return true;
        }
    };

    // Materialize the limited polynomial once for the caller. In space the
    // anchor is the exact conserved mean. In space-time the input cell mean is
    // the reference state, since the temporal predictor mean can be nonphysical.
    template <size_t modes, size_t count>
    inline bool apply(std::array<State, modes> &q, State const &anchor, double gamma, double &theta,
        std::array<State, count> &values) {
        theta = 1.;
        if (!admissible(anchor, gamma)) {
            return false;
        }
        // Relative floors avoid a density/pressure floor in arbitrary code units.
        constexpr double margin = 1.e-12;
        Bounds const bounds{anchor, gamma, margin * anchor[0], margin * pressure(anchor, gamma)};
        values = synthesis(q);
        for (auto const &value : values) {
            if (!bounds.restrict_theta(value, theta)) {
                return false;
            }
        }
        if constexpr (modes == 20) {
            if (!bounds.restrict_theta(center_state(q), theta)) {
                return false;
            }
        }
        if (theta == 1.) {
            return true;
        }
        // Step into the admissible interval before rounding the modal rescaling.
        theta *= 1. - 64. * std::numeric_limits<double>::epsilon();
        double factor = theta;
        for (int attempt = 0; attempt < 3; ++attempt) {
            if constexpr (modes == 35) {
                q[0] = interpolate(anchor, q[0], factor);
            }
            for (size_t m = 1; m < modes; ++m) {
                for (double &v : q[m]) {
                    v *= factor;
                }
            }
            values = synthesis(q);
            bool valid = std::all_of(
                values.begin(), values.end(), [&](State const &u) { return bounds.interior(u); });
            if constexpr (modes == 20) {
                valid = valid && bounds.interior(center_state(q));
            }
            if (valid) {
                return true;
            }
            // Reevaluate with more margin if rounding on this high-Mach state
            // crossed the boundary. The last attempt is the admissible anchor.
            factor = attempt == 0 ? .5 : 0.;
            theta *= factor;
        }
        return false;
    }

}    // namespace positivity_detail

// Conservative Zhang-Shu-type scaling at all spatial GLL nodes and at the
// CK expansion center. The limiter never alters the constant coefficient.
inline bool limit_positive(Modal &cell, double gamma, double &theta) {
    Nodes values;
    return positivity_detail::apply(cell, cell[0], gamma, theta, values);
}

}    // namespace unitiger_dg4

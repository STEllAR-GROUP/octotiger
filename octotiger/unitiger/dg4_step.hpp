#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "octotiger/unitiger/dg4_basis.hpp"
#include "octotiger/unitiger/dg4_euler.hpp"
#include "octotiger/unitiger/dg4_positivity.hpp"
#include "octotiger/unitiger/dg4_predict.hpp"

namespace unitiger_dg4 {

namespace step_detail {

    constexpr std::array<int, 3> linear_mode{{index(1, 0, 0), index(0, 1, 0), index(0, 0, 1)}};

    // Continuous Legendre squared norms divided by the reference cell volume.
    inline constexpr auto mass = [] {
        std::array<double, 20> result{};
        for (int m = 0; m < 20; ++m) {
            auto const p = exponents(m);
            result[m] = 1. / ((2 * p[0] + 1) * (2 * p[1] + 1) * (2 * p[2] + 1));
        }
        return result;
    }();

    struct Grid
    {
        size_t n;
        bool periodic;
        std::array<size_t, 3> stride;

        size_t neighbor(size_t cell, int axis, int side) const {
            auto const s = stride[axis];
            auto const coordinate = (cell / s) % n;
            if (side < 0) {
                return coordinate ? cell - s : (periodic ? cell + (n - 1) * s : cell);
            }
            return coordinate + 1 < n ? cell + s : (periodic ? cell - (n - 1) * s : cell);
        }
    };

    enum class Detection
    {
        smooth,
        troubled,
        invalid
    };

    inline Detection detect(Modal const &cell) {
        State total{}, highest{};
        for (int m = 0; m < 20; ++m) {
            auto const p = exponents(m);
            bool const cubic = p[0] + p[1] + p[2] == 3;
            for (int f = 0; f < 5; ++f) {
                double const energy = step_detail::mass[m] * cell[m][f] * cell[m][f];
                total[f] += energy;
                if (cubic) {
                    highest[f] += energy;
                }
            }
        }
        // Fields with zero mean momentum can contain only roundoff. Scale the
        // momentum noise floor by the local Euler momentum scale sqrt(rho E).
        double const epsilon = 128. * std::numeric_limits<double>::epsilon();
        auto result = Detection::smooth;
        for (int f = 0; f < 5; ++f) {
            double const scale2 =
                f == 0 || f == 4 ? cell[0][f] * cell[0][f] : cell[0][0] * cell[0][4];
            if (!std::isfinite(total[f])) {
                return Detection::invalid;
            }
            if (highest[f] > (total[f] + epsilon * epsilon * scale2) / 81.) {
                result = Detection::troubled;
            }
        }
        return result;
    }

}    // namespace step_detail

inline bool troubled(Modal const &cell) {
    return step_detail::detect(cell) != step_detail::Detection::smooth;
}

// The Legendre P1 coefficient is a center-to-face increment. Limit this
// increment in primitive variables while retaining the conservative mean.
inline void limit_linear(Modal &cell, std::array<State, 3> const &minus,
    std::array<State, 3> const &plus, double gamma) {
    using step_detail::linear_mode;
    State const mean = cell[0];
    State const w = primitive(mean, gamma);
    double const velocity2 = w[1] * w[1] + w[2] * w[2] + w[3] * w[3];
    for (int m = 1; m < 20; ++m) {
        auto const p = exponents(m);
        if (p[0] + p[1] + p[2] >= 2) {
            cell[m] = {};
        }
    }
    for (int axis = 0; axis < 3; ++axis) {
        State &slope = cell[linear_mode[axis]];
        State dw{};
        dw[0] = slope[0];
        dw[4] = slope[4] + .5 * velocity2 * slope[0];
        for (int j = 1; j <= 3; ++j) {
            dw[j] = (slope[j] - w[j] * slope[0]) / mean[0];
            dw[4] -= w[j] * slope[j];
        }
        dw[4] *= gamma - 1.;
        State const left = primitive(minus[axis], gamma);
        State const right = primitive(plus[axis], gamma);
        for (int f = 0; f < 5; ++f) {
            dw[f] = std::isfinite(dw[f]) ?
                minmod_theta(.5 * (w[f] - left[f]), dw[f], .5 * (right[f] - w[f])) :
                0.;
        }
        slope[0] = dw[0];
        slope[4] = dw[4] / (gamma - 1.) + .5 * velocity2 * dw[0];
        for (int j = 1; j <= 3; ++j) {
            slope[j] = w[j] * dw[0] + mean[0] * dw[j];
            slope[4] += mean[0] * w[j] * dw[j];
        }
    }
}

namespace step_detail {

    inline void limit_cell(
        Modal &cell, std::vector<Modal> const &mesh, size_t i, Grid const &grid, double gamma) {
        std::array<State, 3> minus, plus;
        for (int axis = 0; axis < 3; ++axis) {
            minus[axis] = mesh[grid.neighbor(i, axis, -1)][0];
            plus[axis] = mesh[grid.neighbor(i, axis, 1)][0];
        }
        limit_linear(cell, minus, plus, gamma);
    }

    inline bool volume(
        Modal &candidate, SpaceTime &predictor, double dt_over_dx, double gamma, double &theta) {
        predictor = predict(candidate, dt_over_dx, gamma);
        TimeNodes u;
        if (!positivity_detail::apply(predictor, candidate[0], gamma, theta, u)) {
            return false;
        }
        for (int axis = 0; axis < 3; ++axis) {
            Nodes average{};
            for (int time = 0; time < 4; ++time) {
                double const weight = .5 * weights[time];
                for (int j = 0; j < 64; ++j) {
                    auto const value = flux(u[64 * time + j], axis, gamma);
                    for (int f = 0; f < 5; ++f) {
                        average[j][f] += weight * value[f];
                    }
                }
            }
            auto const moments = weighted_test(average);
            // P'_k = sum_{j=k-1,k-3,...} (2j+1)P_j. The mass ratio
            // M_j/M_k cancels (2j+1) and leaves (2k+1).
            for (int m = 1; m < 20; ++m) {
                auto p = exponents(m);
                int const k = p[axis];
                double const scale = 2. * dt_over_dx * (2 * k + 1);
                for (int j = k - 1; j >= 0; j -= 2) {
                    p[axis] = j;
                    State const &moment = moments[index(p[0], p[1], p[2])];
                    for (int f = 0; f < 5; ++f) {
                        candidate[m][f] += scale * moment[f];
                    }
                }
            }
        }
        return true;
    }

    inline Nodes trace(SpaceTime const &predictor, int axis, int side, double gamma) {
        // Restrict the normal Legendre coordinate to its endpoint. The two
        // tangential coordinates and time form an ordinary 3D total-degree polynomial.
        Modal coefficients{};
        int const tangent1 = (axis + 1) % 3;
        int const tangent2 = (axis + 2) % 3;
        for (int m = 0; m < 35; ++m) {
            auto const p = exponents(m);
            auto &c = coefficients[index(p[tangent1], p[tangent2], p[3])];
            double const sign = side < 0 && (p[axis] & 1) ? -1. : 1.;
            for (int f = 0; f < 5; ++f) {
                c[f] += sign * predictor[m][f];
            }
        }
        Nodes result = synthesis(coefficients);
        if (std::any_of(result.begin(), result.end(),
                [gamma](State const &u) { return !admissible(u, gamma); })) {
            // Restriction changes floating-point summation order. At the edge
            // of admissibility, use the identical evaluation certified by volume().
            auto const full = synthesis(predictor);
            for (int k = 0; k < 64; ++k) {
                std::array<int, 3> x;
                x[axis] = side > 0 ? 3 : 0;
                x[tangent1] = k % 4;
                x[tangent2] = k / 4 % 4;
                result[k] = full[x[0] + 4 * (x[1] + 4 * (x[2] + 4 * (k / 16)))];
            }
        }
        return result;
    }

    inline void lift(
        Modal &candidate, Modal const &face_moments, int axis, int side, double dt_over_dx) {
        for (int m = 0; m < 20; ++m) {
            auto const p = exponents(m);
            int const normal = p[axis];
            double const endpoint = side < 0 && (normal & 1) ? -1. : 1.;
            double const factor = -side * dt_over_dx * (2 * normal + 1) * endpoint;
            auto const &face = face_moments[index(p[(axis + 1) % 3], p[(axis + 2) % 3], 0)];
            for (int f = 0; f < 5; ++f) {
                candidate[m][f] += factor * face[f];
            }
        }
    }

    inline void surface(Modal &left_cell, Modal &right_cell, SpaceTime const &left_predictor,
        SpaceTime const &right_predictor, int axis, int boundary, double dt_over_dx, double gamma) {
        // boundary is -1, 0, +1 for lower outflow, interior, upper outflow.
        Nodes numerical;
        if (boundary) {
            auto const interior = trace(left_predictor, axis, boundary, gamma);
            for (int k = 0; k < 64; ++k) {
                numerical[k] = flux(interior[k], axis, gamma);
            }
        } else {
            auto const left = trace(left_predictor, axis, 1, gamma);
            auto const right = trace(right_predictor, axis, -1, gamma);
            for (int k = 0; k < 64; ++k) {
                numerical[k] = hllc(left[k], right[k], axis, gamma);
            }
        }
        // Projection onto time degree zero integrates the common flux in time.
        auto const moments = weighted_test(numerical);
        if (boundary) {
            lift(left_cell, moments, axis, boundary, dt_over_dx);
        } else {
            lift(left_cell, moments, axis, 1, dt_over_dx);
            lift(right_cell, moments, axis, -1, dt_over_dx);
        }
    }

    // Prepare each next z plane before lifting into it. In a periodic mesh plane
    // zero stays live until the wrap face, alongside the two marching planes.
    inline bool sweep_planes(std::vector<Modal> &candidate, Grid const &grid, double dt_over_dx,
        double gamma, std::vector<unsigned char> &activated) {
        size_t const area = grid.stride[2];
        size_t const count = std::min(grid.n, grid.periodic ? size_t{3} : size_t{2});
        std::vector<SpaceTime> planes(area * count);
        auto plane = [&](size_t z) {
            size_t const slot = grid.periodic && z != 0 ? 1 + (z - 1) % 2 : z % 2;
            return planes.data() + slot * area;
        };
        auto prepare_plane = [&](size_t z) {
            SpaceTime *const data = plane(z);
            for (size_t row = 0; row < area; ++row) {
                size_t const i = z * area + row;
                double input_theta, predictor_theta;
                if (!limit_positive(candidate[i], gamma, input_theta) ||
                    !volume(candidate[i], data[row], dt_over_dx, gamma, predictor_theta)) {
                    return false;
                }
                activated[i] = input_theta < 1. || predictor_theta < 1.;
            }
            return true;
        };
        if (!prepare_plane(0)) {
            return false;
        }
        for (size_t z = 0; z < grid.n; ++z) {
            if (z + 1 < grid.n && !prepare_plane(z + 1)) {
                return false;
            }
            size_t const first = z * area;
            SpaceTime const *const current = plane(z);
            size_t const next_z = z + 1 < grid.n ? z + 1 : (grid.periodic ? 0 : z);
            SpaceTime const *const next = plane(next_z);
            for (size_t row = 0; row < area; ++row) {
                size_t const i = first + row;
                for (int axis = 0; axis < 3; ++axis) {
                    size_t const coord = i / grid.stride[axis] % grid.n;
                    if (!grid.periodic && coord == 0) {
                        surface(candidate[i], candidate[i], current[row], current[row], axis, -1,
                            dt_over_dx, gamma);
                    }
                    size_t const j = grid.neighbor(i, axis, 1);
                    int const boundary = !grid.periodic && coord + 1 == grid.n ? 1 : 0;
                    SpaceTime const &right = axis == 2 ? next[row] : current[j - first];
                    surface(candidate[i], candidate[j], current[row], right, axis, boundary,
                        dt_over_dx, gamma);
                }
            }
        }
        return true;
    }

}    // namespace step_detail

// One ADER step on an n^3 uniform mesh (x fastest). A rejected step leaves
// the old solution intact so the caller can retry with a shorter timestep.
// On success limited counts distinct cells touched by Persson or positivity
// at any stage, even when the same cell activated more than one limiter.
inline bool step(std::vector<Modal> &cells, int n, double dt_over_dx, double gamma, bool periodic,
    size_t &limited) {
    limited = 0;
    if (n <= 0 || !(dt_over_dx > 0.) || !std::isfinite(dt_over_dx) || !(gamma > 1.)) {
        return false;
    }
    size_t const width = static_cast<size_t>(n);
    if (cells.empty() || cells.size() / width / width != width || cells.size() % width ||
        (cells.size() / width) % width) {
        return false;
    }
    step_detail::Grid const grid{width, periodic, {{1, width, width * width}}};
    std::vector<Modal> candidate = cells;
    std::vector<unsigned char> activated(cells.size());
    if (!step_detail::sweep_planes(candidate, grid, dt_over_dx, gamma, activated)) {
        return false;
    }
    for (auto const &cell : candidate) {
        if (!admissible(cell[0], gamma)) {
            return false;
        }
    }
    for (size_t i = 0; i < cells.size(); ++i) {
        auto const detection = step_detail::detect(candidate[i]);
        if (detection == step_detail::Detection::invalid) {
            return false;
        }
        if (detection == step_detail::Detection::troubled) {
            step_detail::limit_cell(candidate[i], candidate, i, grid, gamma);
            activated[i] = 1;
        }
        double theta;
        if (!limit_positive(candidate[i], gamma, theta)) {
            return false;
        }
        if (theta < 1.) {
            activated[i] = 1;
        }
    }
    limited = std::count(activated.begin(), activated.end(), 1);
    cells.swap(candidate);
    return true;
}

}    // namespace unitiger_dg4

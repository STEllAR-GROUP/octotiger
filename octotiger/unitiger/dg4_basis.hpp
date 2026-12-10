#pragma once

#include <array>
#include <cmath>
#include <cstddef>

namespace unitiger_dg4 {

using State = std::array<double, 5>;
using Modal = std::array<State, 20>;
using SpaceTime = std::array<State, 35>;
using Nodes = std::array<State, 64>;
using TimeNodes = std::array<State, 256>;

inline constexpr double inner_node = 0.447213595499957939281834733746;
inline constexpr std::array<double, 4> nodes{{-1., -inner_node, inner_node, 1.}};
inline constexpr std::array<double, 4> weights{{1. / 6., 5. / 6., 5. / 6., 1. / 6.}};

namespace basis_detail {

    constexpr int tetrahedron(int const degree) {
        return (degree + 1) * (degree + 2) * (degree + 3) / 6;
    }

    inline constexpr auto powers = [] {
        std::array<std::array<int, 4>, 35> table{};
        int n = 0;
        for (int t = 0; t <= 3; ++t) {
            for (int z = 0; z <= 3 - t; ++z) {
                for (int y = 0; y <= 3 - t - z; ++y) {
                    for (int x = 0; x <= 3 - t - z - y; ++x) {
                        table[n++] = {{x, y, z, t}};
                    }
                }
            }
        }
        return table;
    }();

}    // namespace basis_detail

// Packed powers (x,y,z,t) are nonnegative and have sum at most three.
constexpr int index(int const x, int const y, int const z, int const t = 0) {
    constexpr std::array<int, 4> time_offset{{0, 20, 30, 34}};
    int const p = 3 - t;
    return time_offset[t] + basis_detail::tetrahedron(p) - basis_detail::tetrahedron(p - z) +
        y * (p - z + 1) - y * (y - 1) / 2 + x;
}

constexpr std::array<int, 4> exponents(int const mode) {
    return basis_detail::powers[mode];
}

namespace basis_detail {

    inline constexpr auto slots = [] {
        std::array<int, 35> table{};
        for (int m = 0; m < 35; ++m) {
            auto const p = exponents(m);
            table[m] = p[0] + 4 * (p[1] + 4 * (p[2] + 4 * p[3]));
        }
        return table;
    }();

    template <bool continuous_mass>
    inline constexpr auto scale = [] {
        // Restore all three outer coefficients once after the three contractions.
        constexpr std::array<double, 4> row{
            {1. / 12., 1. / 4., 5. / 12., continuous_mass ? 7. / 12. : 1. / 4.}};
        std::array<double, 20> result{};
        for (int m = 0; m < 20; ++m) {
            auto const p = exponents(m);
            result[m] = row[p[0]] * row[p[1]] * row[p[2]];
        }
        return result;
    }();

    template <int retained, int stride>
    inline void project_line(State *line) {
        constexpr double root5 = 2.23606797749978969640917366873;
        for (size_t field = 0; field < State{}.size(); ++field) {
            double const left = line[0][field];
            double const left_inner = line[stride][field];
            double const right_inner = line[2 * stride][field];
            double const right = line[3 * stride][field];
            double const outer = right + left;
            double const inner = right_inner + left_inner;
            line[0][field] = std::fma(5., inner, outer);
            if constexpr (retained >= 3) {
                line[2 * stride][field] = outer - inner;
            }
            if constexpr (retained >= 2) {
                double const odd_outer = right - left;
                double const odd_inner = right_inner - left_inner;
                line[stride][field] = std::fma(root5, odd_inner, odd_outer);
                if constexpr (retained == 4) {
                    line[3 * stride][field] = std::fma(-root5, odd_inner, odd_outer);
                }
            }
        }
    }

    template <int retained, int stride>
    inline void evaluate_line(State *line) {
        if constexpr (retained == 1) {
            line[stride] = line[0];
            line[2 * stride] = line[0];
            line[3 * stride] = line[0];
        } else {
            for (size_t field = 0; field < State{}.size(); ++field) {
                double outer_even = line[0][field];
                double inner_even = outer_even;
                double outer_odd = line[stride][field];
                double inner_odd = outer_odd;
                if constexpr (retained >= 3) {
                    double const quadratic = line[2 * stride][field];
                    outer_even += quadratic;
                    inner_even = std::fma(-0.2, quadratic, inner_even);
                }
                if constexpr (retained == 4) {
                    double const cubic = line[3 * stride][field];
                    outer_odd += cubic;
                    inner_odd -= cubic;
                }
                inner_odd *= inner_node;
                line[0][field] = outer_even - outer_odd;
                line[stride][field] = inner_even - inner_odd;
                line[2 * stride][field] = inner_even + inner_odd;
                line[3 * stride][field] = outer_even + outer_odd;
            }
        }
    }

    template <bool project, int retained, int stride>
    inline void transform_lines(State *group) {
        for (int offset = 0; offset < stride; ++offset) {
            if constexpr (project) {
                project_line<retained, stride>(group + offset);
            } else {
                evaluate_line<retained, stride>(group + offset);
            }
        }
    }

    template <int dimensions, int axis, bool project>
    inline void sweep(State *buffer) {
        constexpr int stride = 1 << (2 * axis);
        constexpr int groups = 1 << (2 * (dimensions - axis - 1));
        for (int group = 0; group < groups; ++group) {
            // Up to three untransformed higher coordinates are packed in base four.
            int const degree = (group & 3) + ((group >> 2) & 3) + (group >> 4);
            State *const line = buffer + group * 4 * stride;
            switch (degree) {
            case 0:
                transform_lines<project, 4, stride>(line);
                break;
            case 1:
                transform_lines<project, 3, stride>(line);
                break;
            case 2:
                transform_lines<project, 2, stride>(line);
                break;
            case 3:
                transform_lines<project, 1, stride>(line);
                break;
            }
        }
        if constexpr (project && axis > 0) {
            sweep<dimensions, axis - 1, project>(buffer);
        } else if constexpr (!project && axis + 1 < dimensions) {
            sweep<dimensions, axis + 1, project>(buffer);
        }
    }

    template <int dimensions, size_t count>
    inline auto synthesize(std::array<State, count> const &coefficients) {
        std::array<State, 1 << (2 * dimensions)> result;
        for (size_t m = 0; m < count; ++m) {
            result[slots[m]] = coefficients[m];
        }
        // Each line reads only its live modal prefix and writes all four nodal slots.
        sweep<dimensions, 0, false>(result.data());
        return result;
    }

    template <bool continuous_mass>
    inline Modal project(Nodes values) {
        sweep<3, 2, true>(values.data());
        Modal result;
        for (size_t m = 0; m < result.size(); ++m) {
            for (size_t field = 0; field < State{}.size(); ++field) {
                result[m][field] = scale<continuous_mass>[m] * values[slots[m]][field];
            }
        }
        return result;
    }

}    // namespace basis_detail

inline Nodes synthesis(Modal const &coefficients) {
    return basis_detail::synthesize<3>(coefficients);
}

inline TimeNodes synthesis(SpaceTime const &coefficients) {
    return basis_detail::synthesize<4>(coefficients);
}

inline Modal analysis(Nodes const &values) {
    return basis_detail::project<false>(values);
}

// GLL quadrature moments divided by the continuous Legendre mass for weak DG.
inline Modal weighted_test(Nodes const &values) {
    return basis_detail::project<true>(values);
}

}    // namespace unitiger_dg4

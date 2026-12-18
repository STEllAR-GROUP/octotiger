#include "octotiger/stf_multipole.hpp"

#include <hpx/serialization/input_archive.hpp>
#include <hpx/serialization/output_archive.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#ifndef NDEBUG
void check_fresh(const real& value) {
    const real poison = std::numeric_limits<real_type>::signaling_NaN();
    if (std::memcmp(&value, &poison, sizeof(real)) != 0)
        throw std::runtime_error("missing debug initialization");
}
#endif

template <std::size_t Components>
std::size_t check_field(std::size_t cells, std::size_t planes = Components) {
    fmm_field<Components> field;
    if constexpr (Components == 0) field.resize(cells, planes);
    else field.resize(cells);
    for (std::size_t c = 0; c < planes; ++c) {
        for (std::size_t i = 0; i < cells; ++i) {
#ifndef NDEBUG
            check_fresh(field(c, i));
#endif
            field(c, i) = c * cells + i;
        }
    }

    std::vector<char> bytes;
    {
        hpx::serialization::output_archive save(bytes);
        save << field;
    }
    fmm_field<Components> received;
    hpx::serialization::input_archive load(bytes);
    load >> received;
    if (received.size() != cells) throw std::runtime_error("wrong FMM cell count");
    if (received.components() != planes) throw std::runtime_error("wrong FMM plane count");
    for (std::size_t i = 0; i < planes * cells; ++i) {
        if (received.data()[i] != i) throw std::runtime_error("wrong FMM coefficient order");
    }

    for (auto next_size : {cells + 2, cells}) {
        received.resize(next_size);
        if (received.components() != planes) throw std::runtime_error("resize changed FMM layout");
        for (std::size_t c = 0; c < planes; ++c) {
            for (std::size_t i = 0; i < cells; ++i) {
                if (received(c, i) != field(c, i))
                    throw std::runtime_error("resizing changed an FMM coefficient");
            }
#ifndef NDEBUG
            for (std::size_t i = cells; i < next_size; ++i) check_fresh(received(c, i));
#endif
        }
    }
    return bytes.size();
}

void check_cartesian_components() {
    constexpr int expected[20] = {1,2,3,4,5,6,7,8,9,-13,10,11,12,13,14,-23,15,16,-26,-28};
    for (auto planes : {16, 20, 25, 29, 36, 40}) {
        multipole_field field;
        field.resize(1, planes);
        for (int c = 0; c < planes; ++c) field(c, 0) = c + 1;
        for (int c = 0; c < 20; ++c) {
            if (multipole_component(field, c, 0) != (planes == 16 || planes == 25 || planes == 36 ? expected[c] : c + 1))
                throw std::runtime_error("incorrect Cartesian moment reconstruction");
        }
    }
}

void check_signed_translation() {
    // Signed masses exercise the density-time-derivative solve, whose dipole
    // is generally nonzero at the center established by the density solve.
    constexpr std::array<std::array<double, 3>, 3> points{{{1,2,3}, {-2,0.25,1}, {2,-1,-0.5}}};
    constexpr double masses[] = {-2, 0.75, 3};
    constexpr std::array<double, 3> shift{0.5, -0.75, 1.5};
    std::array<double, stf::component_count> combined{};
    std::array<double, 20> expected{};
    for (std::size_t p = 0; p != points.size(); ++p) {
        std::array<double, stf::component_count> moments;
        moments[0] = masses[p];
        stf::translate_point(moments, points[p]);
        for (std::size_t c = 0; c != moments.size(); ++c) combined[c] += moments[c];

        std::array<double, 3> x;
        double r2 = 0;
        for (int i = 0; i < 3; ++i) {
            x[i] = points[p][i] + shift[i];
            r2 += x[i] * x[i];
        }
        int c = 0;
        expected[c++] += masses[p];
        for (int i = 0; i < 3; ++i) expected[c++] += masses[p] * x[i];
        for (int i = 0; i < 3; ++i) {
            for (int j = i; j < 3; ++j)
                expected[c++] += masses[p] * (x[i]*x[j] - (i == j) * r2 / 3);
        }
        for (int i = 0; i < 3; ++i) {
            for (int j = i; j < 3; ++j) {
                for (int k = j; k < 3; ++k) {
                    const double trace = (i == j) * x[k] + (j == k) * x[i] + (i == k) * x[j];
                    expected[c++] += masses[p] * (x[i]*x[j]*x[k] - trace * r2 / 5);
                }
            }
        }
    }
    stf::translate_moments(combined, shift);
    for (std::size_t c = 0; c < expected.size(); ++c) {
        const double result = stf::cartesian_component(c, [&](int p) { return combined[p]; });
        if (!(std::abs(result - expected[c]) < 1e-13))
            throw std::runtime_error("incorrect STF multipole translation");
    }
}

int main() {
    check_field<20>(0);
    check_field<3>(7);
    check_field<20>(64);
    check_field<0>(0, 16);
    constexpr std::size_t cells = 64;
    const auto raw_bytes = check_field<0>(cells, 20);
    const auto compact_bytes = check_field<0>(cells, 16);
    if (raw_bytes != compact_bytes + 4 * cells * sizeof(real))
        throw std::runtime_error("compact FMM archive size mismatch");
    const auto extra_bytes = 9 * cells * sizeof(real);
    if (check_field<0>(cells, 29) != raw_bytes + extra_bytes ||
        check_field<0>(cells, 25) != compact_bytes + extra_bytes)
        throw std::runtime_error("degree four must add nine source coefficients");
    const auto fifth_bytes = 11 * cells * sizeof(real);
    if (check_field<0>(cells, 40) != raw_bytes + extra_bytes + fifth_bytes ||
        check_field<0>(cells, 36) != compact_bytes + extra_bytes + fifth_bytes)
        throw std::runtime_error("degree five must add eleven more source coefficients");
    check_cartesian_components();
    check_signed_translation();
}

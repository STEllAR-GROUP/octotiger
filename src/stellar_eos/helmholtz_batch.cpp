// Four independent Helmholtz temperature inversions on an AVX2 CPU.
// Distributed under the Boost Software License, Version 1.0 (see LICENSE).
#include <array>
#include <cstddef>

#include <immintrin.h>

#include "helmholtz_evaluation.hpp"
#include "octotiger/stellar_eos/helmholtz_eos.hpp"

namespace {

struct FourLanes {
    using Value = __m256d;
    using Indices = int __attribute__((vector_size(16)));

    static Value splat(double value) {
        return _mm256_set1_pd(value);
    }
    static Value maximum(Value a, Value b) {
        return _mm256_blendv_pd(a, b, _mm256_cmp_pd(a, b, _CMP_LT_OQ));
    }
    static Value soundSpeed(Value square) {
        auto const negative = _mm256_cmp_pd(square, splat(0.0), _CMP_LT_OQ);
        return _mm256_sqrt_pd(_mm256_blendv_pd(square, splat(0.0), negative));
    }
    static Indices index(Value coordinate, double low, double step, int nodes) {
        Indices index;
        for (int lane = 0; lane < 4; ++lane) {
            index[lane] = helmholtz_detail::cellIndex(coordinate[lane], low, step, nodes);
        }
        return index;
    }
    static Indices offsets(Indices i, Indices j, int stride) {
        return i * stride + j;
    }
    template<class T>
    static auto element(T value, size_t lane) {
        return value[lane];
    }
    template<class F>
    static Value pack(F const &f) {
        return Value{f(0), f(1), f(2), f(3)};
    }
    template<size_t N>
    static Value load(std::array<double, N> const &values, Indices i) {
        return _mm256_i32gather_pd(values.data(), reinterpret_cast<__m128i>(i), sizeof(double));
    }
    template<class Table>
    static Value loadNode(Table const &table, Indices, Indices, Indices offsets) {
        static_assert(sizeof(table.front()) == sizeof(double) * std::tuple_size<typename Table::value_type>::value,
                "Table rows must be contiguous for SIMD gathers");
        return _mm256_i32gather_pd(table.front().data(), reinterpret_cast<__m128i>(offsets), sizeof(double));
    }
};

}  // namespace

std::array<helm_eos::State, 4> helm_eos::statesFromEnergyAvx2(std::array<double, 4> const &rho,
        std::array<double, 4> const &internal, std::array<double, 4> const &abar,
        std::array<double, 4> const &zbar) {
    using namespace helmholtz_detail;
    EosValues<FourLanes::Value> state;
    state.rho = _mm256_loadu_pd(rho.data());
    state.abar = _mm256_loadu_pd(abar.data());
    state.zbar = _mm256_loadu_pd(zbar.data());
    state.T = FourLanes::splat(kTemperatureFloor);
    evaluate<FourLanes>(state);

    std::array<TemperatureBracket, 4> brackets;
    std::array<State, 4> result;
    std::array<bool, 4> active;
    int remaining = 0;
    for (size_t lane = 0; lane < result.size(); ++lane) {
        auto &bracket = brackets[lane];
        bracket = {internal[lane] / rho[lane], kTemperatureFloor, t.back(), t.back() - kTemperatureFloor};
        double temperature = state.T[lane];
        active[lane] = !bracket.start(temperature, state.e[lane], amu / kb, abar[lane], zbar[lane]);
        remaining += active[lane];
        result[lane] = {temperature, state.p[lane], state.cs[lane]};
        state.T[lane] = temperature;
    }
    for (int iteration = 0; remaining != 0 && iteration < kMaximumIterations; ++iteration) {
        if (remaining == 1) {
            size_t const lane = std::find(active.begin(), active.end(), true) - active.begin();
            eos_t tail{};
            tail.rho = rho[lane];
            tail.abar = abar[lane];
            tail.zbar = zbar[lane];
            tail.T = state.T[lane];
            for (; iteration < kMaximumIterations; ++iteration) {
                helmholtz_eos(&tail);
                if (brackets[lane].advance(tail.T, tail.e, tail.cv, t.back())) {
                    result[lane] = {tail.T, tail.p, tail.cs};
                    return result;
                }
            }
            break;
        }
        evaluate<FourLanes>(state);
        for (size_t lane = 0; lane < result.size(); ++lane) {
            if (active[lane]) {
                double temperature = state.T[lane];
                if (brackets[lane].advance(temperature, state.e[lane], state.cv[lane], t.back())) {
                    result[lane] = {temperature, state.p[lane], state.cs[lane]};
                    active[lane] = false;
                    --remaining;
                }
                state.T[lane] = temperature;
            }
        }
    }
    if (remaining != 0) {
        throw std::runtime_error("Helmholtz temperature inversion failed to converge");
    }
    return result;
}

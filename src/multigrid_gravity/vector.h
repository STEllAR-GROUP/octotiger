#pragma once
#include "real.h"

namespace octotiger::multigrid::detail {
template <class T, int N>
class Vector {
    T values[N];
public:
    Vector() { poison_numeric(values, N); }
    Vector(T value) { std::fill_n(values, N, value); }

    T& operator[](int i) { assert(i >= 0 && i < N); return values[i]; }
    T const& operator[](int i) const { assert(i >= 0 && i < N); return values[i]; }

    Vector operator+(Vector const& other) const {
        Vector result;
        for (int i = 0; i < N; ++i) result[i] = values[i] + other[i];
        return result;
    }
    Vector operator*(T factor) const {
        Vector result;
        for (int i = 0; i < N; ++i) result[i] = values[i] * factor;
        return result;
    }
};
}

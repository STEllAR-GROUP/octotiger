#pragma once
#include "real.h"
#include <memory>
#include <mpi.h>

namespace octotiger::multigrid::detail {
// x varies fastest, as in the original stencil and MPI subarray types.
template <class T, int NX, int NY, int NZ>
class Array3d {
    std::unique_ptr<T[]> data;
    static int index(int x, int y, int z) {
        assert(x >= 0 && x < NX && y >= 0 && y < NY && z >= 0 && z < NZ);
        return x + NX * (y + NY * z);
    }
public:
    explicit Array3d(bool allocate_now = false) {
        if (allocate_now) allocate();
    }
    static constexpr int size() { return NX * NY * NZ; }
    void allocate() { if (!data) data.reset(allocate_numeric<T>(size())); }
    Array3d& operator=(T value) { std::fill_n(data.get(), size(), value); return *this; }
    T* ptr() { return data.get(); }
    T const* ptr() const { return data.get(); }
    T& operator()(int x, int y, int z) { return data[index(x, y, z)]; }
    T const& operator()(int x, int y, int z) const { return data[index(x, y, z)]; }

    T divergence(int i, int j, int k) const {
        auto p = &(*this)(i, j, k);
        return p[1] + p[-1] + p[NX] + p[-NX] + p[NX*NY] + p[-NX*NY] - 6 * *p;
    }
    T oct_avg(int i, int j, int k) const {
        auto p = &(*this)(i, j, k);
        auto q = p + NX * NY;
        return (p[0] + p[1] + p[NX] + p[NX+1] + q[0] + q[1] + q[NX] + q[NX+1]) * 0.125;
    }
    T interp(int i2, int j2, int k2) const {
        // Tensor product of the original three-point interpolation weights.
        static constexpr double w[] = {-3.0/32, 30.0/32, 5.0/32};
        T sum = 0;
        for (int l = 0; l < 3; ++l) {
            int i = (i2 >> 1) + (l - 1) * (2 * (i2 & 1) - 1);
            for (int n = 0; n < 3; ++n) {
                int j = (j2 >> 1) + (n - 1) * (2 * (j2 & 1) - 1);
                for (int m = 0; m < 3; ++m) {
                    int k = (k2 >> 1) + (m - 1) * (2 * (k2 & 1) - 1);
                    sum += (*this)(i,j,k) * (w[l] * w[n] * w[m]);
                }
            }
        }
        return sum;
    }
    static void mpi_datatype(MPI_Datatype* result, int x0, int x1, int y0, int y1,
            int z0, int z1, MPI_Datatype element) {
        int sizes[] = {NX, NY, NZ};
        int starts[] = {x0, y0, z0};
        int lengths[] = {x1-x0+1, y1-y0+1, z1-z0+1};
        MPI_Type_create_subarray(3, sizes, lengths, starts, MPI_ORDER_FORTRAN, element, result);
        MPI_Type_commit(result);
    }
};
}

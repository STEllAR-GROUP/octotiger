// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/gravity/multigrid_options.hpp"
#include "../real.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <type_traits>

namespace octotiger::multigrid::detail {

// A row evaluates the exterior multipole including the fourth-order cube-mean
// correction. The first omitted cube-average term is of order h^6.
// Input coordinates and the full cell width use units of the domain width,
// with the expansion center at the origin. The caller supplies -1/domain_width.
template<int Degree>
class hanawa_boundary_rows {
    static_assert(Degree >= 0 && Degree <= max_boundary_multipole_degree);
    static constexpr int order = Degree + 4;
    static constexpr int numerator_order = 2 * order;

    // Number of Cartesian monomials through degree n in 2D and 3D.
    static constexpr int triangle(int n) { return (n + 1) * (n + 2) / 2; }
    static constexpr int tetrahedron(int n) { return (n + 1) * (n + 2) * (n + 3) / 6; }
    static constexpr int index2(int n, int i, int j) { return i * (2*n + 3 - i) / 2 + j; }

    // Homogeneous numerator H_n(x,y,z) of the degree-n field H_n/r^(2n+1).
    // Entry (n,i,j) multiplies x^i y^j z^(n-i-j).
    std::array<double, tetrahedron(order)> coefficients_;
    static constexpr int index3(int n, int i, int j) { return tetrahedron(n-1) + index2(n,i,j); }

    template<int N>
    static constexpr double power(double x) {
        if constexpr (N == 0) return 1.;
        else if constexpr (N == 1) return x;
        else {
            const double half = power<N/2>(x);
            if constexpr (N % 2) return half * half * x;
            else return half * half;
        }
    }

    // At maximum refinement, 1/r^(2*order+1) can overflow although the
    // physical potential is finite. Factor 2^16 out of each reciprocal r²
    // at high order and absorb its power into the common numerator once.
    static constexpr bool scale_high_order = order >= 16;
    static constexpr double radial_scale = scale_high_order ? 0x1p16 : 1.;

    struct unit_amplitude { static constexpr double value = 1.; };
    struct scaled_amplitude { double value; };
    using amplitude = std::conditional_t<scale_high_order, scaled_amplitude, unit_amplitude>;
    [[no_unique_address]] amplitude amplitude_;

    using spherical_coefficients = std::array<double, (order+1)*(order+1)>;

    struct folded_coefficients : spherical_coefficients {
        [[no_unique_address]] amplitude units;
    };

    static folded_coefficients fold(double gm, const double* moments, double h,
                                    const std::array<double, 3>& dipole) {
        folded_coefficients result;
        // Dipole coefficients in the doubled real-harmonic normalization.
        result[0] = gm;
        result[1] = Degree >= 1 ? dipole[1] : 0.;
        result[2] = Degree >= 1 ? dipole[2] : 0.;
        result[3] = Degree >= 1 ? dipole[0] : 0.;
        constexpr int physical_size = (Degree + 1) * (Degree + 1);
        if constexpr (Degree >= 2) {
            std::copy_n(moments, physical_size - 4, result.begin() + 4);
        }
        std::fill(result.begin() + std::max(4, physical_size), result.end(), 0.);
        if constexpr (scale_high_order) {
            // Keep the radial rescaling independent of the input mass units.
            // Both power-of-two factors remain normal even for subnormal input.
            double largest = 0.;
            for (int i = 0; i < physical_size; ++i)
                largest = std::max(largest, std::abs(result[i]));
            int exponent;
            std::frexp(largest, &exponent);
            exponent = std::clamp(exponent, -1022, 1022);
            result.units.value = std::ldexp(1., exponent);
            const double normalize = std::ldexp(1., -exponent);
            for (int i = 0; i < physical_size; ++i) result[i] *= normalize;
        }

        // The cube mean of a harmonic field is phi - h^4 sum_d D_d^4 phi / 2880.
        // In the production solid-harmonic normalization the derivative sum
        // raises n by four and shifts m by -4,0,+4 with weights 1,14,1 over 8.
        const double h2 = h*h;
        const double factor = -h2*h2/23040.;
        for (int n = Degree; n >= 0; --n) { // read each uncorrected source degree
            const int center = n*(n+1), raised = (n+4)*(n+5);
            for (int m = 0; m <= n; ++m) {
                const double re = factor*result[center+m];
                const double im = m ? factor*result[center-m] : 0.;
                result[raised+m] += 14.*re;
                result[raised+m+4] += re;
                if (m) result[raised-m] += 14.*im;
                result[raised-m-4] += im;
                // S(n,-k) = (-1)^k conjugate(S(n,k)). For k=0 only Re exists.
                const int k = m-4;
                const double sign = k < 0 && m%2 ? -1. : 1.;
                result[raised+std::abs(k)] += sign*re;
                if (k != 0) result[raised-std::abs(k)] += (k<0 ? -sign : sign)*im;
            }
        }
        return result;
    }

    static constexpr auto binomial = [] {
        std::array<std::array<int, order+1>, order+1> c{};
        for (int n = 0; n <= order; ++n) {
            c[n][0] = c[n][n] = 1;
            for (int j = 1; j < n; ++j) c[n][j] = c[n-1][j-1] + c[n-1][j];
        }
        return c;
    }();

    void build_cartesian(const spherical_coefficients& a) {
        // H_nm is (x+iy)^m times a sum of z^(n-m-2k) (x*x+y*y)^k.
        // Its leading coefficient is (n+m)!/(2^m m!). Delta H_nm = 0
        // gives the recurrence in k. Expand these short polynomials once.
        coefficients_.fill(0.);
        double diagonal = power<order>(radial_scale);
        for (int m = 0; m <= order; ++m) {
            if (m) diagonal *= 2*m-1;
            double leading = diagonal;
            for (int n = m; n <= order; ++n) {
                const int center = n*(n+1);
                const double re = a[center+m], im = m ? a[center-m] : 0.;
                double radial = leading;
                leading *= n+m+1;
                if (re == 0. && im == 0.) continue;
                for (int k = 0; 2*k <= n-m; ++k) {
                    for (int j = 0; j <= m; ++j) {
                        const double angular = (j%2 ? im : re) *
                            (j&2 ? -binomial[m][j] : binomial[m][j]);
                        const double term = radial * angular;
                        for (int t = 0; t <= k; ++t) {
                            const int ix = m-j+2*(k-t), iy = j+2*t;
                            coefficients_[index3(n,ix,iy)] += term * binomial[k][t];
                        }
                    }
                    const int z_power = n-m-2*k;
                    radial *= -double(z_power*(z_power-1)) / (4.*(k+1)*(m+k+1));
                }
            }
        }
    }

public:
    // moments begins at degree two (index 4 in a full signed-m array); the
    // nonzero-order real and imaginary parts are already doubled by Poisson.
    hanawa_boundary_rows(double gm, const double* moments, double h,
            const std::array<double, 3>& dipole = {}) {
        const auto folded = fold(gm, moments, h, dipole);
        amplitude_ = folded.units;
        build_cartesian(folded);
    }

    struct row_type {
        std::array<double,numerator_order+1> coefficients;
        double transverse_r2;
        [[no_unique_address]] amplitude units;

        double operator()(double u) const {
            double p = coefficients.back();
            for (int i = numerator_order-1; i >= 0; --i) p = p*u + coefficients[i];
            const double inverse_r2 = 1./(u*u + transverse_r2);
            return ((std::sqrt(inverse_r2)*power<order>(inverse_r2 / radial_scale))*p) * units.value;
        }
    };

    struct plane_type {
        std::array<double,triangle(numerator_order)> coefficients;
        double w;
        [[no_unique_address]] amplitude units;

        row_type line(double v) const {
            row_type row;
            poison_numeric(row.coefficients.data(), row.coefficients.size());
            row.transverse_r2 = v*v + w*w;
            row.units = units;
            for (int i = 0; i <= numerator_order; ++i) {
                const double* column = coefficients.data() + index2(numerator_order,i,0);
                const int last = numerator_order-i;
                double p = column[last];
                for (int j = last-1; j >= 0; --j) p = p*v + column[j];
                row.coefficients[i] = p;
            }
            return row;
        }
    };

private:
    template<int Axis>
    plane_type restrict_plane(double w) const {
        plane_type plane;
        auto& b = plane.coefficients;
        poison_numeric(b.data(), b.size());
        plane.w = w;
        plane.units = amplitude_;
        b[0] = coefficients_[0];
        const double w2 = w*w;
        std::array<double, order+1> w_power;
        poison_numeric(w_power.data(), w_power.size());
        w_power[0] = 1.;
        for (int i = 1; i <= order; ++i) w_power[i] = w*w_power[i-1];

        // Common denominator r^(2*order+1). Restrict to w before building
        // its numerator: B_n = (u*u+v*v+w*w)*B_(n-1) + H_n(u,v,w).
        // Descending degree builds B_n in the storage for B_(n-1).
        for (int n = 1; n <= order; ++n) {
            for (int d = 2*n; d >= 0; --d) {
                for (int i = 0; i <= d; ++i) {
                    const int j = d-i, at = index2(numerator_order,i,j);
                    double sum = d <= 2*n-2 ? w2*b[at] : 0.;
                    if (i >= 2) sum += b[index2(numerator_order,i-2,j)];
                    if (j >= 2) sum += b[at-2];
                    if (d <= n) {
                        const int k = n-d;
                        int term;
                        if constexpr (Axis == 0) term = index3(n,i,j);
                        else if constexpr (Axis == 1) term = index3(n,k,i);
                        else term = index3(n,j,k);
                        sum += w_power[k] * coefficients_[term];
                    }
                    b[at] = sum;
                }
            }
        }
        return plane;
    }

public:
    // The row coordinate u follows axis, v follows (axis+1)%3, and the
    // fixed plane coordinate w follows (axis+2)%3.
    plane_type plane(int axis, double w) const {
        assert(axis >= 0 && axis < 3);
        switch (axis) {
            case 0: return restrict_plane<0>(w);
            case 1: return restrict_plane<1>(w);
            default: return restrict_plane<2>(w);
        }
    }
};

} // namespace octotiger::multigrid::detail

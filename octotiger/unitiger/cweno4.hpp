// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "cweno3.hpp"

namespace unitiger_weno {
namespace detail {

template<int D>
struct cubic_layout {
    static_assert(D >= 1 && D <= 3);
    static constexpr int octants = 1 << D;
    static constexpr int cube = D == 3 ? 27 : D == 2 ? 9 : 3;
    static constexpr int pairs = D*(D-1)/2;
    static constexpr int modes = 3*D + 3*pairs + (D == 3);
    static constexpr int columns = modes + cube-1;

    // First the corrected cubic's modes, then the distinct octant coefficients.
    // The latter use ternary digits (0 = absent axis, 1 = minus, 2 = plus).
    static constexpr int digit(int i) { return i == 0 ? 1 : i == 1 ? 3 : 9; }
    static constexpr int pair(int i, int j) {
        return i > j ? pair(j,i) : 3*D+i*(2*D-i-1)/2+j-i-1;
    }
    static constexpr int square_linear(int squared, int linear) {
        return 3*D + pairs + squared*(D-1) + linear - (linear > squared);
    }
    static constexpr double indicator(int k) {
        if (k < D) return 1.0;
        if (k < 2*D) return 13.0/3.0;
        if (k < 3*D) return 781.0/20.0;
        if (k < 3*D+pairs) return 7.0/6.0;
        if (k < 3*D+3*pairs) return 47.0/10.0;
        return 61.0/48.0;
    }

    // Map every nonempty subset of axes to its multilinear mode and to
    // its one-sided difference on each octant. These tables are static.
    struct mapping {
        std::array<int,cube> cube_mode{};
        std::array<std::array<int,octants>,octants> octant_index{};
        constexpr mapping() {
            for (int mask = 1; mask < octants; ++mask) {
                int first = -1, second = -1, count = 0;
                for (int d = 0; d < D; ++d) if (mask & (1 << d)) {
                    if (!count) first = d;
                    if (count == 1) second = d;
                    ++count;
                }
                const int mode = count == 1 ? first : count == 2 ? pair(first,second) : modes-1;
                for (int s = 0; s < octants; ++s) {
                    int index = 0;
                    for (int d = 0; d < D; ++d) if (mask & (1 << d))
                        index += (1+((s >> d) & 1))*digit(d);
                    octant_index[s][mask] = index;
                    cube_mode[index] = mode;
                }
            }
        }
    };
    static constexpr mapping map{};
    // The squared derivative norm has a fixed, diagonal metric on our
    // reference cube, including the repeated lower-dimensional octant modes.
    static constexpr auto metric = []() {
        std::array<double,columns> result{};
        for (int k = 0; k < modes; ++k) result[k] = indicator(k);
        for (int r = 1; r < cube; ++r) result[modes+r-1] = indicator(map.cube_mode[r]);
        return result;
    }();
};

// A cube axis has compile-time stride 1, 3 or 9. Keeping it constant lets
// the compiler pack the independent difference pairs without alias checks.
template<int D, class F>
inline void cubic_axes(F&& visit) {
    visit(std::integral_constant<int,0>{});
    if constexpr (D > 1) visit(std::integral_constant<int,1>{});
    if constexpr (D > 2) visit(std::integral_constant<int,2>{});
}

template<int D, class Cube, class Pair>
inline void transform_cube(Cube& a, Pair pair) {
    using L = cubic_layout<D>;
    cubic_axes<D>([&](auto axis_index) {
        constexpr int axis = decltype(axis_index)::value;
        constexpr int step = L::digit(axis);
        for (int base = 0; base < L::cube; base += 3*step)
            for (int i = base; i < base+step; ++i)
                pair(a[i], a[i+step], a[i+2*step]);
    });
}

// Fit the 3^D cube plus the 2D outer axial cells. The pseudoinverse splits
// into parity blocks on this reflection-symmetric stencil. Applying those
// small blocks directly avoids a dense 19 by 32 multiply per field.
template<int D, class Field, class Real, class Row>
void cubic_candidates(const Field& field, int center, Real mean,
        const std::array<int,D>& stride, const std::array<int,cubic_layout<D>::cube>& cells,
        Row& q) {
    using L = cubic_layout<D>;
    std::array<Real,L::cube> a;
#ifndef NDEBUG
    a.fill(Real(std::numeric_limits<double>::signaling_NaN()));
#endif
    a[0] = 0.0;
    for (int r = 1; r < L::cube; ++r) a[r] = field[cells[r]] - mean;
    // Tensor products of one-sided differences are the octant coefficients.
    transform_cube<D>(a, [](Real base, Real& lo, Real& hi) {
        lo = base-lo;
        hi -= base;
    });
    for (int r = 1; r < L::cube; ++r) q[L::modes+r-1] = a[r];

    // Convert to the tensor interpolant on the inner cube. Digits are now
    // monomial powers 0,1,2 of the integer cell offsets.
    transform_cube<D>(a, [](Real, Real& lo, Real& hi) {
        const Real odd = 0.5*(hi+lo);
        hi = 0.5*(hi-lo);
        lo = odd;
    });

    // Each expression below forms the corrected central coefficient, i.e.
    // twice the optimal coefficient minus the mean of all octant coefficients.
    constexpr double second_moment = 2.0/3.0; // mean of {-1,0,+1} squared
    constexpr int inner_norm = 2*L::cube/3;
    Real rhs_sum(0.0);
    cubic_axes<D>([&](auto i_index) {
        constexpr int i = decltype(i_index)::value;
        constexpr int p = L::digit(i);
        const Real lo = field[center-2*stride[i]] - mean, hi = field[center+2*stride[i]] - mean;
        Real intercept = a[p], even_mean = a[2*p];
        if constexpr (D == 3) {
            const int transverse_twos = L::cube-1-2*p;
            intercept -= second_moment*second_moment*a[p+transverse_twos];
            even_mean += second_moment*second_moment*(a[transverse_twos]+a[L::cube-1]);
        }
        cubic_axes<D>([&](auto j_index) {
            constexpr int j = decltype(j_index)::value;
            if constexpr (i != j) {
                constexpr int t = L::digit(j);
                even_mean += second_moment*(a[2*t]+a[2*(p+t)]);
                Real mixed_cubic = a[p+2*t];
                if constexpr (D == 3) mixed_cubic += second_moment*a[L::cube-1-p];
                q[L::square_linear(j,i)] = 2.0*mixed_cubic;
                if constexpr (i < j) {
                    Real mixed_quadratic = a[p+t];
                    if constexpr (D == 3) mixed_quadratic += 2.0*second_moment*a[L::cube-1-p-t];
                    q[L::pair(i,j)] = mixed_quadratic;
                }
            }
        });
        // The inner fit measures linear + pure cubic. The antisymmetric
        // outer axial pair measures linear + four times pure cubic.
        const Real cubic = (0.25*(hi-lo)-intercept)/3.0;
        q[2*D+i] = 2.0*cubic;
        q[i] = 2.0*(intercept-cubic)-a[p];
        q[D+i] = inner_norm*even_mean + 4.0*(lo+hi);
        rhs_sum += q[D+i];
    });
    // The even normal matrix has constant diagonal and off-diagonal.
    constexpr double diag = inner_norm + 32;
    constexpr double off = D == 1 ? 0 : D == 2 ? 4 : 12;
    constexpr double common = off/(diag+(D-1)*off);
    for (int i = 0; i < D; ++i) q[D+i] = (2.0/(diag-off))*(q[D+i]-common*rhs_sum);
    if constexpr (D == 3) q[L::modes-1] = a[(L::cube-1)/2];
}

template<int D, class Row, class Emit>
void cubic_face_differences(const Row& q, Emit emit) {
    using L = cubic_layout<D>;
    cubic_axes<D>([&](auto axis_index) {
        constexpr int axis = decltype(axis_index)::value;
        for (int side = 0; side < 2; ++side) {
            const double n = side ? 0.5 : -0.5;
            const auto base = n*q[axis] + q[D+axis]/6.0;
            if constexpr (D == 1) {
                emit(axis,side,0,base);
            } else {
                const auto transverse = [&](int t) {
                    return gauss_offset*(q[t] + n*q[L::pair(axis,t)] +
                        (q[L::square_linear(axis,t)]-q[2*D+t])/6.0);
                };
                const int t = axis == 0 ? 1 : 0;
                const auto y = transverse(t);
                if constexpr (D == 2) {
                    emit(axis,side,0,base-y);
                    emit(axis,side,1,base+y);
                } else {
                    const int v = 3-axis-t;
                    const auto z = transverse(v);
                    const auto cross = (q[L::pair(t,v)]+n*q[L::modes-1])/12.0;
                    emit(axis,side,0,(base-z)-(y-cross));
                    emit(axis,side,1,(base-z)+(y-cross));
                    emit(axis,side,2,(base+z)-(y+cross));
                    emit(axis,side,3,(base+z)+(y+cross));
                }
            }
        }
    });
}

template<int D, class Row, class Emit>
void cubic_child_differences(const Row& row, Emit emit) {
    using L = cubic_layout<D>;
    // Mean of t, t²-1/12, t³-t/4 on a half cell: s/4, 0, -s/32.
    for (int s = 0; s < L::octants; ++s) {
        double v(0.0);
        for (int i = 0; i < D; ++i) {
            const double xi = s & (1 << i) ? 0.25 : -0.25;
            v += xi*(row[i] - 0.125*row[2*D+i]);
            for (int j = i+1; j < D; ++j)
                v += xi*(s & (1 << j) ? 0.25 : -0.25)*row[L::pair(i,j)];
        }
        if constexpr (D == 3) {
            const double xyz = ((s ^ (s>>1) ^ (s>>2)) & 1) ? 1.0/64.0 : -1.0/64.0;
            v += xyz*row[L::modes-1];
        }
        emit(s,v);
    }
}

// Blend the nine candidate polynomials independently in each target cell.
// Real is a double or a pack with one independent target cell per lane.
template<int D, bool Children = false, class Rows, class Norm, class Real, class Valid>
inline void blend_cubic_faces(Rows& q, int nf, Norm& norm, Real epsilon, Valid valid_smallest) {
    using L = cubic_layout<D>;
    using std::min;
    constexpr int points = 1 << (D-1), nodes = 2*D*points;
    for (int k = 0; k < L::columns; ++k) norm[k] *= L::metric[k];
    Real central = epsilon;
    for (int k = 0; k < L::modes; ++k) central += norm[k];
    Real smallest = central;
    std::array<Real,L::octants> weights;
#ifndef NDEBUG
    weights.fill(Real(std::numeric_limits<double>::signaling_NaN()));
#endif
    for (int s = 0; s < L::octants; ++s) {
        Real den = epsilon;
        for (int mask = 1; mask < L::octants; ++mask)
            den += norm[L::modes+L::map.octant_index[s][mask]-1];
        weights[s] = den;
        smallest = min(smallest, den);
    }
    if (!valid_smallest(smallest))
        throw std::runtime_error("Invalid CWENO4 smoothness indicators");
    const Real ratio = smallest/central;
    const Real wc = L::octants*ratio*ratio;  // d_c/d_s = number of octants
    Real total = wc;
    for (auto& w : weights) {
        const Real r = smallest/w;
        w = r*r;
        total += w;
    }
    const Real inv_total = 1.0/total;
    std::array<Real,L::cube> octant_weight;
    octant_weight.fill(Real(0.0));
    for (int s = 0; s < L::octants; ++s) {
        const Real w = weights[s]*inv_total;
        for (int mask = 1; mask < L::octants; ++mask)
            octant_weight[L::map.octant_index[s][mask]] += w;
    }

    // Once the octants have been blended, reuse their columns for face
    // differences. They hold all 24 face states in 3D (8 in 2D, 2 in 1D).
    static_assert(L::cube-1 >= nodes);
    for (int f = 0; f < nf; ++f) {
        auto& row = q[f];
        for (int k = 0; k < L::modes; ++k) row[k] *= wc*inv_total;
        // Multiply the independent signed octant coefficients contiguously.
        // Only the subsequent sums share a destination mode.
        for (int r = 1; r < L::cube; ++r) row[L::modes+r-1] *= octant_weight[r];
#if defined(__GNUC__)
#pragma GCC unroll 27
#endif
        for (int r = 1; r < L::cube; ++r) row[L::map.cube_mode[r]] += row[L::modes+r-1];
        if constexpr (Children) {
            detail::cubic_child_differences<D>(row,[&](int s,double v) { row[L::modes+s] = v; });
        } else detail::cubic_face_differences<D>(row, [&](int axis, int side, int point, Real value) {
            row[L::modes+(2*axis+side)*points+point] = value;
        });
    }
}

} // namespace detail

template<int D, class Phys, bool Children = false, class State, class Store>
void reconstruct_cell4(const State& u, int center, const std::array<int,D>& stride,
        double h, Store&& store) {
    using L = detail::cubic_layout<D>;
#ifdef OCTOTIGER_MAX_NUMBER_FIELDS
    constexpr int max_fields = std::max(Phys::spc_i + 5, OCTOTIGER_MAX_NUMBER_FIELDS);
#else
    constexpr int max_fields = Phys::spc_i + 5;
#endif
    const int nf = static_cast<int>(u.size());
    if (nf < Phys::spc_i || nf > max_fields)
        throw std::runtime_error("CWENO4 state exceeds the configured hydro field layout");

    detail::scratch<int,L::cube> cells;
    cells[0] = center;
    detail::cubic_axes<D>([&](auto axis_index) {
        constexpr int axis = decltype(axis_index)::value;
        constexpr int step = L::digit(axis);
        for (int i = 0; i < step; ++i) {
            cells[i+step] = cells[i]-stride[axis];
            cells[i+2*step] = cells[i]+stride[axis];
        }
    });
    detail::scratch<double,max_fields> mean;
    detail::scratch<std::array<double,L::columns>,max_fields> q;
    for (int f = 0; f < nf; ++f) {
        mean[f] = u[f][center];
        detail::cubic_candidates<D>(u[f], center, mean[f], stride, cells, q[f]);
    }

    // All fields share these weights. Project through J0 once per distinct
    // coefficient, reusing a one-sided coefficient among octants as applicable.
    std::array<double,L::columns> norm{};
    const double internal = detail::for_scaled_components<D,Phys>(mean, q, nf, [&](auto component) {
        for (int k = 0; k < L::columns; ++k) {
            const double value = component(k);
            norm[k] += value*value;
        }
    });
    detail::blend_cubic_faces<D,Children>(q, nf, norm, h,
        [](double value) { return value > 0.0 && std::isfinite(value); });
    detail::store_admissible_points<D,Phys,Children>(mean,
        [&](int point, int f) { return q[f][L::modes+point]; }, nf, internal, store,[&] {
            return detail::cold_face_bounds<D,Phys,double>(stride,
                [&](int f,int off) {return u[f][center+off];});
        });
}

} // namespace unitiger_weno

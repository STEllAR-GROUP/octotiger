// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace unitiger_sod {

// Standard Sod tube at x=0: (rho,u,p)_L=(1,0,1),
// (rho,u,p)_R=(1/8,0,1/10), gamma=7/5.
struct state {
    double density, momentum, energy;
};

struct waves {
    double head, tail, contact, shock;
};

namespace reference_detail {

constexpr state conserved(double density, double velocity, double pressure) {
    const double momentum = density*velocity;
    return {density, momentum, 2.5*pressure + 0.5*momentum*velocity};
}

// Solve the scalar left-rarefaction/right-shock matching condition once:
// 5*sqrt(7/5)*(1-p^(1/7)) = (p-1/10)*sqrt((20/3)/(p+1/60)).
// The constants below are the high-precision root and profiles rounded to
// binary64, independent of the numerical face solver and its wave estimates.
constexpr double p_star = 0.303130178050646823857711077563;
constexpr waves speeds{-1.183215956619923208513465658312,
    -0.070272812561183269614864678900, 0.927452620048949949082167482844,
    1.752155732030178163704776106922};
constexpr state left = conserved(1, 0, 1), right = conserved(0.125, 0, 0.1);
// rho*_L=p_star^(5/7), rho*_R=(1/8)*(10*p_star+1/6)/(10*p_star/6+1).
constexpr state left_star = conserved(0.426319428178495193853397785583, speeds.contact, p_star);
constexpr state right_star = conserved(0.265573711705307064709010397686, speeds.contact, p_star);

inline state fan(double xi) {
    const double c0 = -speeds.head;
    const double ratio = (5.0 - xi/c0)/6.0; // sound speed / c0
    const double ratio2 = ratio*ratio;
    const double rho = ratio2*ratio2*ratio;
    return conserved(rho, (5.0/6.0)*(c0+xi), rho*ratio2);
}

inline state fan_average(double left_xi, double right_xi) {
    // rho, rho*u, and E are polynomials in xi of degree 5, 6, and 7.
    // Four-point Gauss-Legendre integration is exact for all three.
    constexpr double nodes[] = {-0.8611363115940525752, -0.3399810435848562648,
                                 0.3399810435848562648,  0.8611363115940525752};
    constexpr double half_weights[] = {0.1739274225687269287, 0.3260725774312730713,
                                       0.3260725774312730713, 0.1739274225687269287};
    const double center = (left_xi+right_xi)*0.5, radius = (right_xi-left_xi)*0.5;
    state sum{0, 0, 0};
    for (int i = 0; i < 4; ++i) {
        const auto u = fan(center + radius*nodes[i]);
        sum.density += half_weights[i]*u.density;
        sum.momentum += half_weights[i]*u.momentum;
        sum.energy += half_weights[i]*u.energy;
    }
    return sum;
}

} // namespace reference_detail

constexpr const waves& wave_speeds() { return reference_detail::speeds; }

inline state point_state(double x, double time) {
    using namespace reference_detail;
    if (!(std::isfinite(x) && std::isfinite(time) && time >= 0))
        throw std::invalid_argument("Invalid Sod reference position or time");
    if (x <= speeds.head*time) return left;
    if (x < speeds.tail*time) return fan(x/time);
    if (x < speeds.contact*time) return left_star;
    if (x < speeds.shock*time) return right_star;
    return right;
}

inline state cell_average(double x_left, double x_right, double time) {
    using namespace reference_detail;
    const double width = x_right - x_left;
    if (!(width > 0 && std::isfinite(width) && std::isfinite(time) && time >= 0))
        throw std::invalid_argument("Invalid Sod reference cell or time");
    const double head = speeds.head*time, tail = speeds.tail*time;
    const double contact = speeds.contact*time, shock = speeds.shock*time;
    if (x_right <= head) return left;
    if (x_left >= shock) return right;
    if (x_left >= tail && x_right <= contact) return left_star;
    if (x_left >= contact && x_right <= shock) return right_star;
    if (x_left >= head && x_right <= tail) return fan_average(x_left/time, x_right/time);

    state sum{0, 0, 0};
    const auto add = [&sum, width](double length, const state& u) {
        const double w = length/width;
        sum.density += w*u.density;
        sum.momentum += w*u.momentum;
        sum.energy += w*u.energy;
    };
    if (x_left < head) add(head - x_left, left);
    const double fan_l = std::max(x_left, head), fan_r = std::min(x_right, tail);
    if (fan_r > fan_l) add(fan_r - fan_l, fan_average(fan_l/time, fan_r/time));
    const double left_width = std::min(x_right, contact) - std::max(x_left, tail);
    if (left_width > 0) add(left_width, left_star);
    const double right_width = std::min(x_right, shock) - std::max(x_left, contact);
    if (right_width > 0) add(right_width, right_star);
    if (x_right > shock) add(x_right - shock, right);
    return sum;
}

} // namespace unitiger_sod

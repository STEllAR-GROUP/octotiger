// Distributed under the Boost Software License, Version 1.0.
#pragma once
#include "octotiger/unitiger/device_math.hpp"
#include "octotiger/unitiger/ssprk104.hpp"
#include <stdexcept>

namespace octotiger::pan_dg {
enum class time_integrator { ssprk3, ssprk54, ssprk104, ader };

constexpr int rk_stages(time_integrator method) {
    switch (method) {
    case time_integrator::ssprk3: return 3;
    case time_integrator::ssprk54: return 5;
    case time_integrator::ssprk104: return 10;
    default: throw std::invalid_argument("ADER uses a space-time predictor");
    }
}

constexpr bool rk_needs_partial(time_integrator method) {
    return method==time_integrator::ssprk54 || method==time_integrator::ssprk104;
}

// A Shu-Osher stage of Spiteri-Ruuth (5,4), Ketcheson (10,4), or SSPRK3.
// Each difference-based blend preserves an exactly stationary state. An
// optional third register is written before its first read. In (10,4) that
// register may alias the initial state if rollback is not required.
struct rk_stage {
    enum operation { euler, blend, save_second, fold_third, finish_five, restart_ten, finish_ten };
    operation op;
    double time, weight, rhs_weight;

    UNITIGER_HD double update(double initial,double current,double dt_rhs,double* partial) const {
        constexpr double a53=0.096059710526147,b53=0.063692468666290,a54=0.386708617503269;
        switch (op) {
        case euler: return current+rhs_weight*dt_rhs;
        case save_second: *partial=current; break;
        case fold_third:
            *partial+=(a53/(1.-a54))*(current-*partial)+(b53/(1.-a54))*dt_rhs;
            break;
        case finish_five: return *partial+(weight*(current-*partial)+rhs_weight*dt_rhs);
        case restart_ten: {
            const double change=(current+rhs_weight*dt_rhs)-initial;
            *partial=initial+0.9*change;
            return initial+0.4*change;
        }
        case finish_ten: return *partial+0.6*((current+rhs_weight*dt_rhs)-*partial);
        case blend: break;
        }
        return initial+(weight*(current-initial)+rhs_weight*dt_rhs);
    }
};

constexpr rk_stage rk_stage_at(time_integrator method,int s) {
    if (s<0 || s>=rk_stages(method)) throw std::invalid_argument("Invalid Pan RK stage");
    using stage=rk_stage;
    if (method==time_integrator::ssprk104)
        return {s==4 ? stage::restart_ten : s==9 ? stage::finish_ten : stage::euler,
            hydro_scheme::ssprk104::time_fraction(s),1.,1./6};
    if (method==time_integrator::ssprk54) {
        constexpr double b1=0.391752226571890,a2=0.555629506348765,b2=0.368410593050371,
            a3=0.379898148511597,b3=0.251891774271694,a4=0.821920045606868,b4=0.544974750228521;
        constexpr double t2=a2*b1+b2, t3=a3*t2+b3;
        constexpr stage rules[]={{stage::euler,0.,1.,b1},{stage::blend,b1,a2,b2},
            {stage::save_second,t2,a3,b3},{stage::fold_third,t3,a4,b4},
            {stage::finish_five,a4*t3+b4,0.386708617503269,0.226007483236906}};
        return rules[s];
    }
    constexpr stage rules[]={{stage::euler,0.,1.,1.},{stage::blend,1.,0.25,0.25},
        {stage::blend,0.5,2./3,2./3}};
    return rules[s];
}
} // namespace octotiger::pan_dg

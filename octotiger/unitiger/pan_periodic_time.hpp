// Distributed under the Boost Software License, Version 1.0.
#pragma once
#include "octotiger/unitiger/pan_ader.hpp"
#include "octotiger/unitiger/pan_rk.hpp"
#include <cstddef>
#include <utility>

namespace octotiger::pan_dg {

struct rk_update {
    const double *base,*state,*rhs;
    double *next,*partial;
    rk_stage rule;
    double dt;
    UNITIGER_HD void operator()(std::size_t i) const {
        next[i]=rule.update(base[i],state[i],dt*rhs[i],partial ? partial+i : nullptr);
    }
};

struct ader_update {
    const double *base,*initial_rhs;
    double* u[ader4::nodes];
    ader4::operation op;
    double dt;
    UNITIGER_HD void operator()(std::size_t i) const {
        const double initial=base[i];
        if (op==ader4::operation::seed) {
            for (int j=0;j<ader4::nodes;++j) u[j][i]=ader4::seed(initial,dt,initial_rhs[i],j);
        } else {
            double rates[ader4::nodes];
            for (int j=0;j<ader4::nodes;++j) rates[j]=u[j][i];
            if (op==ader4::operation::predict)
                for (int j=0;j<ader4::nodes;++j) u[j][i]=ader4::predict(initial,dt,rates,j);
            else u[0][i]=ader4::correct(initial,dt,rates);
        }
    }
};

inline std::size_t time_workspace_size(time_integrator method,std::size_t count) {
    if (method==time_integrator::ader) return (ader4::nodes-1)*count;
    return rk_needs_partial(method) ? count : 0;
}

// Evaluate receives a disjoint, writable residual array. Limit receives a
// disjoint scratch array and a flag identifying ADER's temporal predictors.
// All SSP stages retain the last accepted step for rejection/rollback.
template<class Allocate,class Map,class Copy,class Evaluate,class Limit>
void periodic_time_steps(double* initial,double* stage,double* rhs,std::size_t count,
        double dt,int steps,time_integrator method,Allocate allocate,Map map,Copy copy,
        Evaluate evaluate,Limit limit,double* workspace=nullptr) {
    const auto needed=time_workspace_size(method,count);
    auto extra=needed && !workspace ? allocate(needed) : decltype(allocate(count)){};
    if (!workspace) workspace=extra.get();
    double* base=initial;
    ader_update update{nullptr,nullptr,{},ader4::operation::seed,dt};
    if (method==time_integrator::ader) {
        update.u[0]=stage;
        for (int j=1;j<ader4::nodes;++j) update.u[j]=workspace+(j-1)*count;
    }
    try {
        for (int step=0;step<steps;++step) {
            if (method==time_integrator::ader) {
                update.base=base;
                update.initial_rhs=rhs;
                ader4::step([&](int node,double time,bool) {
                    const auto* state=node<0 ? base : update.u[node];
                    evaluate(state,rhs,(step+time)*dt);
                    if (node>=0) std::swap(update.u[node],rhs);
                },[&](ader4::operation op) {
                    update.op=op;
                    map(count,update);
                    if (op!=ader4::operation::correct)
                        for (auto* u:update.u) limit(u,rhs,true);
                });
                limit(update.u[0],rhs,false);
                std::swap(base,update.u[0]);
            } else {
                for (int s=0;s<rk_stages(method);++s) {
                    const auto rule=rk_stage_at(method,s);
                    const double* current=s==0 ? base : stage;
                    evaluate(current,rhs,(step+rule.time)*dt);
                    map(count,rk_update{base,current,rhs,stage,workspace,rule,dt});
                    limit(stage,rhs,false);
                }
                std::swap(base,stage);
            }
        }
    } catch (...) {
        if (base!=initial) copy(initial,base,count);
        throw;
    }
    if (base!=initial) copy(initial,base,count);
}
} // namespace octotiger::pan_dg

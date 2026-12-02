// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/reconstruction_scheme.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <vector>

namespace weno_amr {

using point = std::array<int,3>;

inline int floor_div(int x, int n) {
    return x/n - (x%n < 0);
}

inline std::vector<point> stencil(unitiger_reconstruction::scheme method) {
    using scheme = unitiger_reconstruction::scheme;
    std::vector<point> offsets{{0,0,0}};
    if (method == scheme::weno1) return offsets;
    for (int i=-2; i<=2; ++i) for (int j=-2; j<=2; ++j) for (int k=-2; k<=2; ++k) {
        const int nonzero = (i!=0)+(j!=0)+(k!=0);
        const int radius = std::max({std::abs(i),std::abs(j),std::abs(k)});
        if ((nonzero == 1 && radius == 1) ||
            (method == scheme::weno3 && nonzero == 3 && radius == 1) ||
            (method == scheme::weno4 && ((nonzero > 1 && radius == 1) || (nonzero == 1 && radius == 2))))
            offsets.push_back({i,j,k});
    }
    return offsets;
}

struct parent_cost {
    int children_cost;
    std::vector<int> inputs;
};

// The closure graph charges one transmission for each distinct input used
// by any number of receiver-side parents. Costs use the same field group.
inline std::vector<bool> receiver_parents(const std::vector<parent_cost>& parents,
        const std::vector<int>& input_cost) {
    using capacity = std::int64_t;
    struct edge { int to, reverse; capacity remaining; };
    const int source=parents.size()+input_cost.size(), sink=source+1;
    std::vector<std::vector<edge>> graph(sink+1);
    auto connect = [&](int a, int b, capacity cost) {
        const int ai=graph[a].size(), bi=graph[b].size();
        graph[a].push_back({b,bi,cost});
        graph[b].push_back({a,ai,0});
    };
    // On a byte tie prefer reusing raw inputs already selected for other
    // parents over an additional sender-side polynomial.
    const capacity scale=parents.size()+1;
    constexpr capacity infinite = std::numeric_limits<capacity>::max()/2;
    for (int i=0; i<int(parents.size()); ++i) {
        connect(source,i,scale*parents[i].children_cost+(parents[i].children_cost!=0));
        for (int input : parents[i].inputs) connect(i,parents.size()+input,infinite);
    }
    for (int i=0; i<int(input_cost.size()); ++i) connect(parents.size()+i,sink,scale*input_cost[i]);
    std::vector<int> level(graph.size()),queue(graph.size()),cursor(graph.size());
    for (;;) {
        std::fill(level.begin(),level.end(),-1);
        int begin=0, end=0;
        queue[end++]=source; level[source]=0;
        while (begin < end) {
            const int v=queue[begin++];
            for (const auto& e : graph[v]) if (e.remaining && level[e.to]<0) {
                level[e.to]=level[v]+1;
                queue[end++]=e.to;
            }
        }
        if (level[sink]<0) break;
        std::fill(cursor.begin(),cursor.end(),0);
        const auto send = [&](auto&& self, int v, capacity bound) -> capacity {
            if (v == sink) return bound;
            for (int& ix=cursor[v]; ix<int(graph[v].size()); ++ix) {
                auto& e=graph[v][ix];
                if (e.remaining && level[e.to]==level[v]+1) {
                    const capacity delta=self(self,e.to,std::min(bound,e.remaining));
                    if (delta) {
                        e.remaining-=delta;
                        graph[e.to][e.reverse].remaining+=delta;
                        return delta;
                    }
                }
            }
            return 0;
        };
        while (send(send,source,infinite)) {}
    }
    std::vector<bool> result(parents.size());
    for (int i=0; i<int(parents.size()); ++i) result[i] = level[i]>=0;
    return result;
}
} // namespace weno_amr

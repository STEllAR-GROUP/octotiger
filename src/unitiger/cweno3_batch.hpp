// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "cweno_batch.hpp"
#include "octotiger/unitiger/cweno3.hpp"

namespace unitiger_weno::detail {

// Every lane represents one of the adjacent target cells on the fastest
// grid axis. Stencil, indicators and face evaluation retain the scalar
// operation order within each lane.
template<int Width>
inline void compute_cweno3_batch(const hydro::state_type& u, int first,
        const std::array<int,3>& stride, double h, batch_context<Width>& ctx) {
    using cell_pack = typename batch_context<Width>::cell_pack;
    constexpr int planes = 8, nodes = 24, modes = coefficients<3>;
    scratch<std::array<cell_pack,nodes>,batch_context<Width>::max_fields> q;
    scratch<int,planes> corner;
    for (int s = 0; s < planes; ++s) {
        int offset = first;
        for (int d = 0; d < 3; ++d) offset += (s & (1 << d)) ? stride[d] : -stride[d];
        corner[s] = offset;
    }
    for (int f = 0; f < ctx.nf; ++f) {
        const double* field = u[f].data();
        const cell_pack mean = ctx.mean[f];
        for (int d = 0; d < 3; ++d) {
            const cell_pack lo = mean-load_cells<cell_pack>(field+first-stride[d]);
            const cell_pack hi = load_cells<cell_pack>(field+first+stride[d])-mean;
            q[f][d] = 0.5*(hi+lo);
            q[f][3+d] = 0.5*(hi-lo);
        }
        scratch<cell_pack,planes> delta;
        for (int s = 0; s < planes; ++s) delta[s] = load_cells<cell_pack>(field+corner[s])-mean;
        for (int i = 0; i < 3; ++i) {
            for (int j = i+1; j < 3; ++j) {
                cell_pack sum(0.0);
                for (int s = 0; s < planes; ++s)
                    sum += (((s >> i) ^ (s >> j)) & 1) ? -delta[s] : delta[s];
                q[f][mixed<3>(i,j)] = sum*(1.0/planes);
            }
        }
    }

    cell_pack central_beta(0.0);
    std::array<std::array<cell_pack,2>,3> axial;
    for (auto& pair : axial) pair.fill(cell_pack(0.0));
    ctx.scaled_components(q, [&](auto component) {
        for (int d = 0; d < 3; ++d) {
            const cell_pack a = component(d), b = component(3+d);
            central_beta += a*a + (52.0/3.0)*b*b;
            axial[d][0] += (a-b)*(a-b);
            axial[d][1] += (a+b)*(a+b);
        }
        for (int k = 6; k < modes; ++k) {
            const cell_pack c = component(k);
            central_beta += (14.0/3.0)*c*c;
        }
    });
    const auto weight = combine_indicators<3>(central_beta, axial, cell_pack(h),
        [](const cell_pack& den) { return sx::all_of((den > 0.0) && sx::isfinite(den)); });

    for (int f = 0; f < ctx.nf; ++f) {
        scratch<cell_pack,modes> coefficient;
        std::copy_n(q[f].begin(),modes,coefficient.begin());
        face_differences<3,cell_pack>(coefficient,weight,[&](int axis,int side,int point,cell_pack v) {
            q[f][(2*axis+side)*4+point] = v;
        });
    }
    ctx.finish(q,0,u,first,stride);
}

} // namespace unitiger_weno::detail

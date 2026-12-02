// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "cweno_batch.hpp"
#include "octotiger/unitiger/cweno4.hpp"

namespace unitiger_weno::detail {

// The centers are consecutive in z. Applying any stencil offset to the
// first center gives a contiguous load across the batch.
template<class Pack>
struct cubic_batch_field {
    const double* data;
    Pack operator[](int index) const { return load_cells<Pack>(data + index); }
};

template<int Width>
inline void compute_cweno4_batch(const hydro::state_type& u, int first,
        const std::array<int,3>& strides, double h, batch_context<Width>& ctx) {
    using cell_pack = typename batch_context<Width>::cell_pack;
    using L = cubic_layout<3>;
    scratch<int,L::cube> cells;
    cells[0] = first;
    cubic_axes<3>([&](auto axis_index) {
        constexpr int axis = decltype(axis_index)::value;
        constexpr int step = L::digit(axis);
        for (int i = 0; i < step; ++i) {
            cells[i+step] = cells[i]-strides[axis];
            cells[i+2*step] = cells[i]+strides[axis];
        }
    });

    scratch<std::array<cell_pack,L::columns>,batch_context<Width>::max_fields> q;
    for (int f = 0; f < ctx.nf; ++f) {
        cubic_candidates<3>(cubic_batch_field<cell_pack>{u[f].data()}, first, ctx.mean[f], strides, cells, q[f]);
    }
    scratch<cell_pack,L::columns> norm;
    norm.fill(cell_pack(0.0));
    ctx.scaled_components(q, [&](auto component) {
        for (int k = 0; k < L::columns; ++k) {
            const cell_pack value = component(k);
            norm[k] += value*value;
        }
    });
    blend_cubic_faces<3>(q, ctx.nf, norm, cell_pack(h), [](const cell_pack& value) {
        return all_of((value > 0.0) && isfinite(value));
    });
    ctx.finish(q,L::modes,u,first,strides);
}

} // namespace unitiger_weno::detail

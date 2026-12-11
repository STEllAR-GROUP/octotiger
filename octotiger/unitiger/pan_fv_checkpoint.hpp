// Distributed under the Boost Software License, Version 1.0.
#pragma once
#include <algorithm>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace octotiger::pan_dg {
inline constexpr int subcell_width=7;
inline constexpr int subcells_per_cell=subcell_width*subcell_width*subcell_width;

// Only selected cells own persistent FV data. Store physical gas energy so
// the representation is independent of the mesh's gravitational potential.
struct pan_fv_checkpoint {
    std::vector<int> selected;
    std::unique_ptr<double[]> values;
    int field_count=5;
    int width() const { return field_count*subcells_per_cell; }

    void resize(std::size_t count,int fields=5) {
        if (fields!=5 && fields!=6) throw std::invalid_argument("Invalid Pan FV field count");
        field_count=fields;
        selected.resize(count);
        values.reset(count ? new double[count*width()] : nullptr);
#ifndef NDEBUG
        std::fill(selected.begin(),selected.end(),-1);
        if (count) std::fill_n(values.get(),count*width(),std::numeric_limits<double>::signaling_NaN());
#endif
    }
};
}

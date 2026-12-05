// Geometry of the rank-local shell of isolated, volume-average gravity data.
#pragma once

#include "../real.h"
#include <array>
#include <map>
#include <vector>

namespace octotiger::multigrid::detail {

class HanawaBoundaryPlan {
    static constexpr int n = PNX - 2;
    struct Span {
        Real* dest;
        int first, end, stride;
    };
    struct Row {
        int v;
        std::size_t span_end;
    };
    struct Plane {
        int level, axis, w;
        std::size_t row_end;
    };
    std::vector<Plane> planes_;
    std::vector<Row> rows_;
    std::vector<Span> spans_;

public:
    class Builder {
        // level, sweep axis, plane, row
        std::map<std::array<int, 4>, std::vector<Span>> rows_;
    public:
        void add_box(int level, const std::array<int, 3>& first, const std::array<int, 3>& size,
                     Real* dest, const std::array<int, 3>& stride);
        HanawaBoundaryPlan finish();
    };

    void clear() const {
        for (const auto& span : spans_)
            for (int i = 0; i < span.end - span.first; ++i)
                span.dest[i * span.stride] = 0.;
    }

    template<class Expand>
    void fill(const std::array<double, 4>& mass_and_center, double inverse_width,
              Expand expand) const {
        std::array<Real, n> values;
        poison_numeric(values.data(), values.size());
        std::size_t p = 0, r = 0, s = 0;
        while (p < planes_.size()) {
            const int level = planes_[p].level;
            const double h = std::ldexp(1. / n, -level);
            const auto expansion = expand(h);
            const auto coord = [&](int axis, int i) {
                return (i + 0.5) * h - 0.5 - mass_and_center[1 + axis];
            };
            do {
                const auto& plane = planes_[p++];
                const int u = plane.axis, v = (u + 1) % 3, w = (u + 2) % 3;
                const auto polynomial = expansion.plane(u, coord(w, plane.w));
                while (r < plane.row_end) {
                    const auto& row = rows_[r++];
                    const auto line = polynomial.line(coord(v, row.v));
                    // Every destination span lies in one block-aligned tile. As
                    // span starts increase, retain overlapping values in scratch
                    // for all copies, even when their recipient blocks differ.
                    int tile_first = 0, tile_end = std::numeric_limits<int>::min(), filled = 0;
                    do {
                        const auto& span = spans_[s++];
                        if (span.first >= tile_end) {
                            const int rem = span.first % n;
                            tile_first = span.first - (rem < 0 ? rem + n : rem);
                            tile_end = tile_first + n;
                            filled = tile_first;
                        }
                        assert(span.end <= tile_end);
                        for (int i = std::max(filled, span.first); i < span.end; ++i)
                            values[i - tile_first] = -inverse_width * line(coord(u, i));
                        filled = std::max(filled, span.end);
                        const auto* from = values.data() + (span.first - tile_first);
                        for (int i = 0; i < span.end - span.first; ++i)
                            span.dest[i * span.stride] = from[i];
                    } while (s < row.span_end);
                }
            } while (p < planes_.size() && planes_[p].level == level);
        }
    }
};

} // namespace octotiger::multigrid::detail

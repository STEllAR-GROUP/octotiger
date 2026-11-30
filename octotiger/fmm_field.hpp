// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/real.hpp"

#include <boost/core/noinit_adaptor.hpp>
#include <hpx/serialization/vector.hpp>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

// One compact plane per Taylor coefficient or spatial component.
template <std::size_t Components>
class fmm_field {
    static_assert(Components > 0);
    using storage_type = std::vector<real, boost::noinit_adaptor<std::allocator<real>>>;
    storage_type values_;

public:
    fmm_field() = default;
    explicit fmm_field(std::size_t cells) { resize(cells); }

    std::size_t size() const noexcept { return values_.size() / Components; }
    real* data() noexcept { return values_.data(); }
    const real* data() const noexcept { return values_.data(); }
    real* component(std::size_t c) noexcept { return data() + c * size(); }
    const real* component(std::size_t c) const noexcept { return data() + c * size(); }
    real& operator()(std::size_t c, std::size_t cell) { return component(c)[cell]; }
    const real& operator()(std::size_t c, std::size_t cell) const { return component(c)[cell]; }

    void fill(real value) { std::fill(values_.begin(), values_.end(), value); }
    void clear() { values_.clear(); }

    void resize(std::size_t cells) {
        const auto previous = size();
        if (cells == previous) return;
        if (cells > values_.max_size() / Components)
            throw std::length_error("FMM field too large");
        if (previous == 0 || cells == 0) {
            values_.resize(cells * Components);
#ifndef NDEBUG
            fill(std::numeric_limits<real_type>::signaling_NaN());
#endif
            return;
        }
        // A changed cell count also changes the distance between planes.
        fmm_field resized(cells);
        for (std::size_t c = 0; c < Components; ++c)
            std::copy_n(component(c), std::min(cells, previous), resized.component(c));
        values_.swap(resized.values_);
    }

    template <class Archive>
    void serialize(Archive& archive, unsigned) {
        archive & values_;
    }
};

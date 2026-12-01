// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/real.hpp"

#include <boost/core/noinit_adaptor.hpp>
#include <hpx/serialization/vector.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

template <std::size_t Components>
struct fmm_planes {
    static constexpr std::size_t components() noexcept { return Components; }
};

// Source multipoles and higher local derivatives vary with the selected layout.
template <>
struct fmm_planes<0> {
protected:
    std::uint8_t planes_ = 20;
public:
    std::size_t components() const noexcept { return planes_; }
};

// One compact plane per Taylor coefficient or spatial component.
template <std::size_t Components>
class fmm_field : private fmm_planes<Components> {
    using storage_type = std::vector<real, boost::noinit_adaptor<std::allocator<real>>>;
    storage_type values_;

public:
    using fmm_planes<Components>::components;
    fmm_field() = default;
    explicit fmm_field(std::size_t cells) { resize(cells); }

    std::size_t size() const noexcept {
        if constexpr (Components == 0)
            switch (components()) {
            case 9: return values_.size() / 9;
            case 36: return values_.size() / 36;
            case 40: return values_.size() / 40;
            case 16: return values_.size() / 16;
            case 25: return values_.size() / 25;
            case 29: return values_.size() / 29;
            default: return values_.size() / 20;
            }
        else
            return values_.size() / Components;
    }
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
        if (cells > values_.max_size() / components())
            throw std::length_error("FMM field too large");
        if (previous == 0 || cells == 0) {
            values_.resize(cells * components());
#ifndef NDEBUG
            fill(std::numeric_limits<real_type>::signaling_NaN());
#endif
            return;
        }
        // A changed cell count also changes the distance between planes.
        fmm_field resized;
        if constexpr (Components == 0) resized.planes_ = this->planes_;
        resized.resize(cells);
        for (std::size_t c = 0; c < components(); ++c)
            std::copy_n(component(c), std::min(cells, previous), resized.component(c));
        values_.swap(resized.values_);
    }

    void resize(std::size_t cells, std::size_t planes) {
        static_assert(Components == 0);
        if ((planes != 9 && planes != 36 && planes != 40 && planes != 16 && planes != 20 && planes != 25 && planes != 29) || (!values_.empty() && planes != components()))
            throw std::invalid_argument("Invalid FMM field layout");
        this->planes_ = static_cast<std::uint8_t>(planes);
        resize(cells);
    }

    template <class Archive>
    void serialize(Archive& archive, unsigned) {
        if constexpr (Components == 0) archive & this->planes_;
        archive & values_;
    }
};

using multipole_field = fmm_field<0>;

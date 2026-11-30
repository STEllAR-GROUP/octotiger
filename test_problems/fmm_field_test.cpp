#include "octotiger/fmm_field.hpp"

#include <hpx/serialization/input_archive.hpp>
#include <hpx/serialization/output_archive.hpp>

#include <cstddef>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

template <std::size_t Components>
void check_field(std::size_t cells) {
    fmm_field<Components> field(cells);
    for (std::size_t c = 0; c < Components; ++c) {
        for (std::size_t i = 0; i < cells; ++i) {
#ifndef NDEBUG
            const real poison = std::numeric_limits<real_type>::signaling_NaN();
            if (std::memcmp(&field(c, i), &poison, sizeof(real)) != 0)
                throw std::runtime_error("missing debug initialization");
#endif
            field(c, i) = c * cells + i;
        }
    }

    std::vector<char> bytes;
    {
        hpx::serialization::output_archive save(bytes);
        save << field;
    }
    fmm_field<Components> received;
    hpx::serialization::input_archive load(bytes);
    load >> received;
    if (received.size() != cells) throw std::runtime_error("wrong FMM cell count");
    for (std::size_t i = 0; i < Components * cells; ++i) {
        if (received.data()[i] != i) throw std::runtime_error("wrong FMM coefficient order");
    }

    for (auto next_size : {cells + 2, cells}) {
        received.resize(next_size);
        for (std::size_t c = 0; c < Components; ++c) {
            for (std::size_t i = 0; i < cells; ++i) {
                if (received(c, i) != field(c, i))
                    throw std::runtime_error("resizing changed an FMM coefficient");
            }
        }
    }
}

int main() {
    check_field<20>(0);
    check_field<3>(7);
    check_field<20>(64);
}

#pragma once

#include <string_view>

namespace silo_tools {

inline bool retired_field(std::string_view name) {
    return name == "lx" || name == "ly" || name == "lz" ||
        name == "zx" || name == "zy" || name == "zz";
}

}

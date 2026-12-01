// Distributed under the Boost Software License, Version 1.0.
#pragma once

namespace unitiger_reconstruction {

enum class scheme { weno3, legacy };

constexpr const char* name(scheme selected) {
    return selected == scheme::weno3 ? "weno3" : "legacy";
}

} // namespace unitiger_reconstruction

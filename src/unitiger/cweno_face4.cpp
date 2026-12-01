// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/cweno_face4.hpp"
#include "octotiger/unitiger/unitiger.hpp"
#include "octotiger/unitiger/hydro.hpp"
#include "octotiger/unitiger/physics.hpp"
#include "octotiger/unitiger/physics_impl.hpp"
#include "octotiger/unitiger/cweno4.hpp"

namespace unitiger_reconstruction {

void reconstruct_face4(scheme reconstruction, const hydro::state_type& u,
        int cell, const std::array<int,3>& strides, double dx, double* traces) {
    const int nf = static_cast<int>(u.size());
    const auto store = [=](int axis, int side, int q, int f, double value) {
        traces[4*((2*axis+side)*nf+f)+q] = value;
    };
    if (reconstruction == scheme::weno4)
        unitiger_weno::reconstruct_cell4<3,physics<3>>(u, cell, strides, dx, store);
    else
        unitiger_weno::reconstruct_cell<3,physics<3>>(u, cell, strides, dx, store);
}

} // namespace unitiger_reconstruction

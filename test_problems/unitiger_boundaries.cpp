// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/unitiger/unitiger.hpp"
#include "octotiger/unitiger/hydro.hpp"
#include "octotiger/unitiger/physics_impl.hpp"
#include "octotiger/unitiger/hydro_impl/boundaries.hpp"

int main() {
    constexpr int n = 8;
    using phys = physics<3>;
    using grid = phys::comp_type<n>;
    constexpr int first = grid::H_BW;
    constexpr int end = first + n;
    grid computer;
    hydro::state_type u;
    hydro::x_type x;
    phys{}.initialize<n>(phys::CONTACT, u, x);

    // A unique density identifies the donor. With vx = 1 and internal
    // energy density 3, only the lower outflow face should lose kinetic energy.
    for (int i : computer.get_indexes(first, grid::NDIR / 2)) {
        u[phys::rho_i][i] = i;
        u[phys::sx_i][i] = i;
        u[phys::egas_i][i] = 3.0 + 0.5 * i;
    }
    auto wrap = [](int i) { return first + (i + n - first) % n; };
    for (auto bc : {grid::PERIODIC, grid::OUTFLOW}) {
        computer.set_bc({bc, bc, grid::PERIODIC, grid::PERIODIC, grid::PERIODIC, grid::PERIODIC});
        computer.boundaries(u, x);
        for (int i = 0; i < grid::H_NX; ++i) {
            const int donor = bc == grid::PERIODIC ? wrap(i) : std::clamp(i, first, end - 1);
            const bool clipped = bc == grid::OUTFLOW && i < first;
            for (int j = 0; j < grid::H_NX; ++j) {
                for (int k = 0; k < grid::H_NX; ++k) {
                    const int cell = grid::to_index(i, j, k);
                    const double rho = grid::to_index(donor, wrap(j), wrap(k));
                    const double momentum = clipped ? 0.0 : rho;
                    if (u[phys::rho_i][cell] != rho || u[phys::sx_i][cell] != momentum ||
                            u[phys::egas_i][cell] != 3.0 + 0.5 * momentum) {
                        std::cerr << "Incorrect " << (bc == grid::PERIODIC ? "periodic" : "outflow")
                                  << " state at (" << i << ", " << j << ", " << k << ")\n";
                        return 1;
                    }
                }
            }
        }
    }
}

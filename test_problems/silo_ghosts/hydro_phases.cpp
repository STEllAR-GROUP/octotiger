// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/grid.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>

namespace {
using point = std::array<int, NDIM>;

bool same_bits(double expected, double actual) {
    return std::isfinite(expected) && std::memcmp(&expected, &actual, sizeof(double)) == 0;
}

// A ghost first arrives with the last non-interior axis in the x, y, z sweep.
int arrival_phase(const point& p) {
    for (int axis = NDIM - 1; axis >= 0; --axis) {
        if (p[axis] < 0 || p[axis] >= INX) return axis + 1;
    }
    return 0;
}

void initialize(grid& reference, grid& staged, bool uniform) {
    for (int i = 0; i < H_NX; ++i) {
        for (int j = 0; j < H_NX; ++j) {
            for (int k = 0; k < H_NX; ++k) {
                const int cell = hindex(i, j, k);
                const bool owned = arrival_phase({i - H_BW, j - H_BW, k - H_BW}) == 0;
                double density = 0.0;
                for (int f = 0; f < opts().n_fields; ++f) {
                    double value = 0.13 * (f + 1);
                    if (uniform) {
                        if (f >= sx_i && f <= lz_i) value = 0.0;
                    } else {
                        value += (0.07 + 0.01 * f) * std::sin(0.25 * cell + 0.19 * f);
                    }
                    if (f >= spc_i) density += value;
                    reference.get_field(f)[cell] = value;
                }
                reference.get_field(rho_i)[cell] = density;
                reference.get_field(egas_i)[cell] = uniform ? 2.0 : 2.0 + 0.3 * std::sin(0.2 * cell);
                for (int f = 0; f < opts().n_fields; ++f) {
                    staged.get_field(f)[cell] = owned ? reference.get_field(f)[cell]
                                                      : std::numeric_limits<double>::quiet_NaN();
                }
            }
        }
    }
}

void fill_new_halo(grid& staged, const grid& reference, int phase) {
    for (int i = 0; i < H_NX; ++i) {
        for (int j = 0; j < H_NX; ++j) {
            for (int k = 0; k < H_NX; ++k) {
                if (arrival_phase({i - H_BW, j - H_BW, k - H_BW}) != phase) continue;
                const int cell = hindex(i, j, k);
                for (int f = 0; f < opts().n_fields; ++f) {
                    staged.get_field(f)[cell] = reference.get_field(f)[cell];
                }
            }
        }
    }
}

bool center_ready(const point& center, int phase) {
    // PPM needs two neighbors on each side along every unopened axis.
    for (int axis = phase; axis < NDIM; ++axis) {
        if (center[axis] < 2 || center[axis] >= INX - 2) return false;
    }
    return true;
}

// Phase -1 checks that even the extra upper face was seeded with its owned U.
// Later, only a face with two ready centers may have replaced that U with flux.
bool check_registers(const grid& staged, const grid& reference, int phase) {
    for (int dim = 0; dim < NDIM; ++dim) {
        for (int i = 0; i < INX + (dim == 0); ++i) {
            for (int j = 0; j < INX + (dim == 1); ++j) {
                for (int k = 0; k < INX + (dim == 2); ++k) {
                    const point right{i, j, k};
                    point left = right;
                    --left[dim];
                    const bool complete = phase >= 0 && center_ready(left, phase) && center_ready(right, phase);
                    const int face = findex(i, j, k);
                    const int seed = hindex(std::min<int>(i, INX - 1) + H_BW,
                        std::min<int>(j, INX - 1) + H_BW, std::min<int>(k, INX - 1) + H_BW);
                    for (int f = 0; f < opts().n_fields; ++f) {
                        const double expected = complete ? reference.get_flux_field(dim, f)[face]
                                                         : reference.get_field(f)[seed];
                        const double actual = staged.get_flux_field(dim, f)[face];
                        if (!same_bits(expected, actual)) {
                            std::cerr << "Phase " << phase << ", axis " << dim << ", face ("
                                      << i << ", " << j << ", " << k << "), field " << f
                                      << " expected " << (complete ? "flux " : "seed ") << expected
                                      << ", got " << actual << '\n';
                            return false;
                        }
                    }
                }
            }
        }
    }
    return true;
}

bool run(bool uniform) {
    opts().cdisc_detect = !uniform;
    grid::get_omega() = uniform ? 0.0 : 0.41;
    grid reference(0.073, {2.345, 0.95, -0.44});
    grid staged(reference.get_dx(), reference.get_xmin());
    initialize(reference, staged, uniform);

    const auto expected = reference.compute_fluxes();
    staged.begin_piecemeal_hydro();
    if (!check_registers(staged, reference, -1)) return false;
    const unsigned all = (1u << geo::direction::count()) - 1;
    const auto plan = hydro_face_exchange_plan::make(all);
    const std::array<unsigned, 4> ready{0, plan.ready_after_axis[XDIM], plan.ready_after_axis[YDIM], all};
    for (int phase = 0; phase <= NDIM; ++phase) {
        if (phase) fill_new_halo(staged, reference, phase);
        staged.compute_piecemeal_hydro(phase, ready[phase]);
        if (!check_registers(staged, reference, phase)) return false;
    }
    const auto actual = staged.finish_piecemeal_hydro();
    // The uniform, nonrotating state ties on wave speed at every face.
    // The same face, quadrature point and states must win in both traversals.
    if (!same_bits(expected.a, actual.a) || !same_bits(expected.x, actual.x) ||
        !same_bits(expected.y, actual.y) || !same_bits(expected.z, actual.z) ||
        actual.dim != expected.dim ||
        !std::equal(expected.ul.begin(), expected.ul.end(), actual.ul.begin(), actual.ul.end(), same_bits) ||
        !std::equal(expected.ur.begin(), expected.ur.end(), actual.ur.begin(), actual.ur.end(), same_bits)) {
        std::cerr << "CFL speed, winning face, or reconstructed states differ for the "
                  << (uniform ? "uniform" : "nonuniform") << " grid\n";
        return false;
    }
    return true;
}
} // namespace

int main() {
    opts().n_species = 5;
    physics<NDIM>::set_n_species(opts().n_species);
    physics<NDIM>::update_n_field();
    opts().n_fields = physics<NDIM>::field_count();
    opts().hydro_host_kernel_type = LEGACY;
    opts().hydro_device_kernel_type = OFF;
    opts().radiation = false;
    opts().dual_energy_sw1 = 0.001;
    opts().dual_energy_sw2 = 0.1;
    grid::static_init();
    return run(false) && run(true) ? 0 : 1;
}

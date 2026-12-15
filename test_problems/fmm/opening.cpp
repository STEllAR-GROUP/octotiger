// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#ifdef OCTOTIGER_HAVE_VC
#include "octotiger/common_kernel/kernel_simd_types.hpp"

namespace octotiger::fmm {
    static_assert(valid_vc_grid_size(8, 4));
    static_assert(!valid_vc_grid_size(10, 4));
    static_assert(valid_vc_grid_size(12, 4));
    static_assert(valid_vc_grid_size(16, 4));
    static_assert(valid_vc_grid_size(10, 1));
    static_assert(!valid_vc_grid_size(9, 1));
}
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <memory>
#include <vector>

#include <hpx/hpx_init.hpp>

#include "octotiger/common_kernel/interaction_constants.hpp"
#include "octotiger/compute_factor.hpp"
#include "octotiger/grid.hpp"
#include "octotiger/grid_fmm.hpp"
#include "octotiger/monopole_interactions/monopole_kernel_interface.hpp"
#include "octotiger/multipole_interactions/util/calculate_stencil.hpp"
#include "octotiger/options.hpp"

namespace {
    constexpr real dx = 0.25;

    // Check the far-field phase independently of the near-field sums below.
    bool check_multipole_stencil() {
        using namespace octotiger::fmm;
        auto const stencil = multipole_interactions::calculate_stencil();
        for (size_t i = 0; i < stencil.stencil_elements.size(); ++i) {
            auto const &offset = stencil.stencil_elements[i];
            real const d2 = sqr(offset.x) + sqr(offset.y) + sqr(offset.z);
            bool const far = d2 > 0 && 1.0 / std::sqrt(d2) <= opts().theta;
            if (stencil.stencil_phase_indicator[i] != far) {
                std::cerr << "Wrong multipole phase at squared distance " << d2 << '\n';
                return false;
            }
        }
        return true;
    }

    real mass(integer source) {
        return 1.0 + (source % 17) * 0.0625;
    }

    // Compute the near field of the entire -x neighbor independently of the
    // packed boundary list, stencil and rounded squared cutoff.
    std::array<real, 4> direct_sum(integer i, integer j, integer k) {
        std::array<real, 4> result{};
        for (integer x = -INX; x < 0; ++x) {
            for (integer y = 0; y < INX; ++y) {
                for (integer z = 0; z < INX; ++z) {
                    integer const parent_squared = sqr((i + INX) / 2 - (x + INX) / 2)
                        + sqr(j / 2 - y / 2) + sqr(k / 2 - z / 2);
                    if (1.0 / std::sqrt(real(parent_squared)) <= opts().theta) {
                        continue;
                    }
                    real const r2 = (sqr(i - x) + sqr(j - y) + sqr(k - z)) * dx * dx;
                    real const potential = mass(gindex(x + INX, y, z)) / std::sqrt(r2);
                    result[0] -= potential;
                    result[1] += (i - x) * dx * potential / r2;
                    result[2] += (j - y) * dx * potential / r2;
                    result[3] += (k - z) * dx * potential / r2;
                }
            }
        }
        return result;
    }

    bool check_boundary(interaction_host_kernel_type host) {
        opts().monopole_host_kernel_type = host;
        auto block = std::make_shared<grid>(dx, std::array<real, NDIM>{0, 0, 0});
        block->set_root(false);
        auto &rho = block->get_field(rho_i);
        std::fill(rho.begin(), rho.end(), 0.0);
        block->compute_multipoles(RHO);

        geo::direction face;
        face.set(-1, 0, 0);
        std::array<bool, geo::direction::count()> empty;
        empty.fill(true);
        empty[face] = false;
        std::vector<neighbor_gravity_type> neighbors(geo::direction::count());
        auto &neighbor = neighbors[face];
        neighbor.direction = face;
        neighbor.is_monopole = true;
        neighbor.data.allocate();
        neighbor.data.local_semaphore = nullptr;
        for (auto const &source : block->get_ilist_n_bnd(face)) {
            neighbor.data.m->push_back(mass(source.second));
        }

        // Multiple packed sources update the same targets. Repeat the scatter
        // with two workers in parallel gravity builds to expose lost updates.
        int trials = 1;
#ifdef OCTOTIGER_HAVE_GRAV_PAR
        if (host == LEGACY) {
            trials = 8;
        }
#endif
        for (int trial = 0; trial < trials; ++trial) {
            octotiger::fmm::monopole_interactions::monopole_kernel_interface(block->get_mon(),
                block->get_com_ptr(), neighbors, RHO, dx, empty, block, false);
            for (integer i = 0; i < INX; ++i) {
                for (integer j = 0; j < INX; ++j) {
                    for (integer k = 0; k < INX; ++k) {
                        auto const expected = direct_sum(i, j, k);
                        auto const &actual = block->get_L()[gindex(i, j, k)];
                        for (int d = 0; d < 4; ++d) {
                            if (!std::isfinite(actual[d]) || std::abs(actual[d] - expected[d])
                                    > 1.e-11 * std::max(1.0, std::abs(expected[d]))) {
                                std::cerr << (host == LEGACY ? "Legacy" : "Vc") << " target "
                                          << i << ',' << j << ',' << k << " component " << d
                                          << " expected " << expected[d] << " got " << actual[d] << '\n';
                                return false;
                            }
                        }
                    }
                }
            }
        }
        return true;
    }
}

int hpx_main(hpx::program_options::variables_map &args) {
    opts().theta = args["theta"].as<real>();
    opts().n_species = 1;
    physics<NDIM>::set_n_species(1);
    physics<NDIM>::update_n_field();
    opts().n_fields = physics<NDIM>::field_count();
    opts().gravity = true;
    opts().radiation = false;
    opts().monopole_device_kernel_type = OFF;
    compute_ilist();
    compute_factor();
    grid::static_init();

    bool passed = check_multipole_stencil();
    passed = check_boundary(LEGACY) && passed;
#ifdef OCTOTIGER_HAVE_VC
    passed = check_boundary(VC) && passed;
#endif
    hpx::finalize();
    return passed ? 0 : 1;
}

int main(int argc, char **argv) {
    hpx::program_options::options_description description("FMM opening angle");
    description.add_options()("theta", hpx::program_options::value<real>()->required(), "Opening angle");
    hpx::init_params parameters;
    parameters.desc_cmdline = description;
    parameters.cfg = {"hpx.os_threads=2"};
    return hpx::init(argc, argv, parameters);
}

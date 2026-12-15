// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include <hpx/hpx_init.hpp>

#include "octotiger/grid.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void check_close(real actual, real expected, char const* message) {
    if (!(std::abs(actual - expected) <= 1.e-13 * std::abs(expected))) {
        std::cerr << message << " expected " << expected << ", got " << actual << '\n';
        throw std::runtime_error(message);
    }
}

void test_prolongation(std::string const& test) {
    // Use the upper octant to exercise the offset in the packed parent data.
    constexpr int first = H_BW + INX / 2;
    constexpr integer lo = 2 * first;
    constexpr integer hi = lo + INX;
    bool const mixture = test == "prolong_species";
    bool const shear = test == "prolong_energy";
    bool const wd = test == "prolong_wd";
    bool const linear = test == "prolong_linear";
    if (!(mixture || shear || wd || linear)) {
        throw std::runtime_error("Unknown grid test");
    }

    opts().eos = wd ? WD : IDEAL;
    grid parent(2.0 / INX, {-1, -1, -1});
    grid child(1.0 / INX, {0, 0, 0});
    auto const gradient = [](real x, real y, real z) {
        return (x + 2 * y - 3 * z) / (16 * INX);
    };
    for (int i = 0; i < H_NX; ++i) {
        for (int j = 0; j < H_NX; ++j) {
            for (int k = 0; k < H_NX; ++k) {
                int const c = hindex(i, j, k);
                real const x = std::clamp(i - first, -1, 1);
                real const g = gradient(i - first, j - first, k - first);
                // At the middle cell the two species have different limited
                // slopes. The shear profile has constant positive thermal energy.
                real const a = linear ? 1 + g : (shear ? 1 : 2 + x);
                real const b = mixture ? 2 - std::abs(x) : (linear ? 1 + 2 * g : 0);
                real const rho = a + b;
                real const sx = shear ? 2 * x : (linear ? 0.5 + g : 0);
                parent.get_field(spc_i)[c] = a;
                parent.get_field(spc_i + 1)[c] = b;
                parent.get_field(rho_i)[c] = rho;
                parent.get_field(sx_i)[c] = sx;
                parent.get_field(egas_i)[c] = linear ? 2 + g :
                    (wd ? ztwd_energy(rho) : 0) + 0.05 + 0.5 * sx * sx / rho;
                parent.get_field(tau_i)[c] = std::pow(0.05, 1.0 / grid::get_fgamma());
            }
        }
    }

    child.set_prolong(parent.get_prolong({lo, lo, lo}, {hi, hi, hi}), parent.get_outflows_raw());
    for (int i = 0; i < INX; ++i) {
        for (int j = 0; j < INX; ++j) {
            for (int k = 0; k < INX; ++k) {
                int const c = hindex(i + H_BW, j + H_BW, k + H_BW);
                real const rho = child.get_field(rho_i)[c];
                real const sx = child.get_field(sx_i)[c];
                real const E = child.get_field(egas_i)[c];
                real const a = child.get_field(spc_i)[c], b = child.get_field(spc_i + 1)[c];
                check_close(rho, a + b, "Child density differs from species sum");
                if (!(rho > 0 && a >= 0 && b >= 0 &&
                        E - 0.5 * sx * sx / rho > (wd ? ztwd_energy(rho) : 0))) {
                    throw std::runtime_error("Invalid child mass or thermal energy");
                }
                if (linear) {
                    real const g = gradient(i * 0.5 - 0.25, j * 0.5 - 0.25, k * 0.5 - 0.25);
                    check_close(a, 1 + g, "Linear first species");
                    check_close(b, 1 + 2 * g, "Linear second species");
                    check_close(sx, 0.5 + g, "Linear momentum");
                    check_close(E, 2 + g, "Linear energy");
                }
            }
        }
    }

    auto const restricted = child.get_restrict();
    for (int f : {rho_i, spc_i, spc_i + 1, sx_i, sy_i, sz_i, egas_i, tau_i, pot_i}) {
        std::size_t index = f * (G_N3 / NCHILD);
        for (int i = first; i < first + INX / 2; ++i) {
            for (int j = first; j < first + INX / 2; ++j) {
                for (int k = first; k < first + INX / 2; ++k) {
                    check_close(restricted[index++], parent.get_field(f)[hindex(i, j, k)],
                        "Restriction did not recover the parent mean");
                }
            }
        }
    }
}

void test_wd_floor() {
    opts().eos = WD;
    grid block(1.0 / INX, {0, 0, 0});
    int const c = hindex(H_BW, H_BW, H_BW);
    auto const advance = [&](real rho, real energy, real momentum) {
        block.get_field(rho_i)[c] = block.get_field(spc_i)[c] = rho;
        block.get_field(spc_i + 1)[c] = 0;
        block.get_field(egas_i)[c] = energy;
        block.get_field(sx_i)[c] = momentum;
        block.get_field(sy_i)[c] = -2 * momentum;
        block.get_field(sz_i)[c] = 3 * momentum;
        block.get_field(tau_i)[c] = opts().tau_floor;
        block.store();
        block.next_u(0, 0, 0); // Isolate the floor from the flux and gravity update.
        check_close(block.get_field(rho_i)[c], std::max(rho, opts().rho_floor), "Density floor");
        return block.get_field(egas_i)[c];
    };

    opts().rho_floor = 1.e-10;
    opts().tau_floor = 1.e-30;
    check_close(advance(5.e-11, ztwd_energy(5.e-11), 0), ztwd_energy(1.e-10),
        "Cold atmosphere below the density floor");

    opts().rho_floor = 1;
    opts().tau_floor = 0.25;
    real const thermal = std::pow(opts().tau_floor, grid::get_fgamma());
    // The old momentum is halved. Evaluate kinetic energy at the final density.
    real const kinetic = 0.5 * 14 * 0.0625 * 0.0625;
    real const moving = advance(0.5, ztwd_energy(0.5) + 14 * 0.125 * 0.125 + thermal, 0.125);
    check_close(block.get_field(sx_i)[c], 0.0625, "Damped momentum");
    check_close(moving, kinetic + ztwd_energy(1) + thermal, "Moving atmosphere energy bound");
    check_close(advance(0, 0, 0), ztwd_energy(1) + thermal, "Empty atmosphere cell");
    check_close(advance(0.5, 20, 0), 10 + 0.5 * thermal, "Hot gas blend");
    check_close(advance(1, 0.5, 0), 0.5, "Unfloored dual-energy state");
}
} // namespace

int hpx_main(int argc, char** argv) {
    int status = 0;
    try {
        if (argc != 2) throw std::runtime_error("Expected a grid test name");
        opts().n_species = 2;
        opts().n_fields = spc_i + opts().n_species;
        opts().hydro = true;
        opts().gravity = opts().radiation = false;
        physcon().A = physcon().B = 1;
        grid::set_fgamma(5.0 / 3.0);
        if (std::string(argv[1]) == "wd_floor") {
            test_wd_floor();
        } else {
            test_prolongation(argv[1]);
        }
    } catch (std::exception const& e) {
        std::cerr << e.what() << '\n';
        status = 1;
    }
    hpx::finalize();
    return status;
}

int main(int argc, char** argv) {
    return hpx::init(argc, argv);
}

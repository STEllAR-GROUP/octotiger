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

enum class boundary { outflow, copy, interior };

// Exercise the real reconstruction and Riemann solve. A stationary ghost next
// to inward-moving gas used to admit mass through the physical face.
void test_boundary_flux(real velocity, boundary mode, real omega = 0) {
    bool const interior = mode == boundary::interior;
    opts().inflow_bc = mode == boundary::copy;
    grid::get_omega() = omega;
    real const dx = (interior ? 0.5 : 2.0) / INX;
    real const lower = interior ? -0.5 : -1.0;
    grid block(dx, {lower, lower, lower});
    real const energy = 1.5 + 1.5 * velocity * velocity;
    for (int c = 0; c < H_N3; ++c) {
        block.get_field(rho_i)[c] = 1;
        block.get_field(spc_i)[c] = 0.25;
        block.get_field(spc_i + 1)[c] = 0.75;
        block.get_field(egas_i)[c] = energy;
        block.get_field(tau_i)[c] = std::pow(1.5, 1.0 / grid::get_fgamma());
        block.get_field(pot_i)[c] = -2;
        for (int d = 0; d < NDIM; ++d) block.get_field(sx_i + d)[c] = velocity;
    }
    if (!interior) {
        for (auto face : geo::face::full_set()) block.set_physical_boundaries(face, 0);
    }
    block.compute_fluxes();
    for (auto face : geo::face::full_set()) {
        int const d = face.get_dimension();
        bool const plus = face.get_side() == geo::PLUS;
        bool const blocked = mode == boundary::outflow && (plus ? velocity < 0 : velocity > 0);
        if (!interior) {
            std::array<int, NDIM> x;
            x.fill(H_BW + INX / 2);
            x[d] = plus ? H_BW + INX : H_BW - 1;
            int const c = hindex(x[0], x[1], x[2]);
            auto const& coords = block.get_X();
            real const grid_speed = d == XDIM ? -omega * coords[YDIM][c] :
                (d == YDIM ? omega * coords[XDIM][c] : 0);
            check_close(block.get_field(sx_i + d)[c], blocked ? grid_speed : velocity,
                "Normal momentum in ghost cell");
        }
        // One 2x2 patch per side. At nonzero omega use a patch off the rotation axis.
        int const start = omega == 0 ? INX / 2 - 1 : 0;
        std::array<integer, NDIM> lo, hi;
        lo.fill(start);
        hi.fill(start + 2);
        lo[d] = plus ? INX : 0;
        hi[d] = lo[d] + 1;
        auto const flux = block.get_flux_restrict(lo, hi, face.get_dimension());
        if (!blocked) {
            if (omega == 0) {
                check_close(flux[rho_i], velocity, "Permitted mass flux");
                check_close(flux[egas_i], velocity * (energy + 1), "Permitted energy flux");
            }
            continue;
        }
        for (int f : {rho_i, spc_i, spc_i + 1, tau_i, pot_i}) {
            check_close(flux[f], 0, "Inward advection at an outflow boundary");
        }
        for (int t = 0; t < NDIM; ++t) {
            if (t != d) check_close(flux[sx_i + t], 0, "Tangential momentum advection");
        }
        real const stress = flux[sx_i + d];
        if (!(stress > 0)) throw std::runtime_error("Missing normal pressure");
        if (omega == 0 || d == ZDIM) {
            check_close(flux[egas_i], 0, "Stationary face energy flux");
        } else {
            // Pressure work divided by stress is a weighted mean grid velocity.
            real const speed = (d == XDIM ? -1 : 1) * flux[egas_i] / stress;
            if (!(speed >= omega * (lower + 0.5 * dx) && speed <= omega * (lower + 1.5 * dx))) {
                throw std::runtime_error("Wrong pressure work on a rotating face");
            }
        }
    }
}

void test_outflow() {
    opts().eos = IDEAL;
    opts().problem = STAR;
    opts().reflect_bc = false;
    opts().hydro_host_kernel_type = LEGACY;
    opts().hydro_device_kernel_type = OFF;
    physics<NDIM>::set_n_species(opts().n_species);
    physics<NDIM>::update_n_field();
    grid::set_scaling_factor(1);
    for (real v : {-0.5, 0.5}) {
        test_boundary_flux(v, boundary::copy);
        test_boundary_flux(v, boundary::interior);
        test_boundary_flux(v, boundary::outflow);
        test_boundary_flux(v, boundary::outflow, 0.25);
    }
}

void test_dwd_translation() {
    opts().problem = DWD;
    opts().eos = WD;
    opts().disable_diagnostics = false;

    // Two unit-mass cores orbit one cell apart. One translation puts a core
    // on the coordinate axis, another moves both off axis in all three dimensions.
    for (auto shift : {std::array<real, NDIM>{0, 0, 0}, {0.5, 0, 0}, {2, -1, 3}}) {
        grid block(1, {shift[0] - 1, shift[1] - 0.5, shift[2] - 0.5});
        for (int c = 0; c < H_N3; ++c) {
            block.get_field(rho_i)[c] = block.get_field(spc_i + 4)[c] = 1.e-30;
            block.get_field(egas_i)[c] = 1;
        }
        for (int s = 0; s < 2; ++s) {
            int const c = hindex(H_BW + s, H_BW, H_BW);
            block.get_field(spc_i + 4)[c] = 0;
            block.get_field(rho_i)[c] = block.get_field(spc_i + 2 * s)[c] = 1;
            block.get_field(sy_i)[c] = s - 0.5;
            block.get_field(egas_i)[c] = ztwd_energy(1) + 0.125;
        }

        // Stage one uses the core species. Later stages infer stellar membership.
        diagnostics_t d;
        for (int stage = 1; stage <= 4; ++stage) {
            d.stage = stage;
            d = block.diagnostics(d);
            if (d.failed) throw std::runtime_error("DWD classification failed");
            for (int s = 0; s < 2; ++s) {
                check_close(d.m[s], 1, "Translated stellar mass");
                check_close(d.com[s][XDIM] - shift[XDIM], s - 0.5, "Translated stellar center");
            }
            d.compute();
            check_close(d.omega, 1, "Binary orbital frequency");
        }
    }
}

void test_entropy_driving(bool single_species) {
    opts().problem = STAR;
    opts().eos = single_species ? IDEAL : WD;
    opts().dual_energy_sw2 = 0.01;
    opts().rho_floor = opts().tau_floor = 0;
    opts().entropy_driving_rate = opts().entropy_driving_time = 1;
    grid::get_omega() = 2 * M_PI; // One orbit per unit time.
    grid block(1, {0, 0, 0});
    real const energy = single_species ? 1 : ztwd_energy(1);
    for (int c = 0; c < H_N3; ++c) {
        block.get_field(rho_i)[c] = block.get_field(spc_i)[c] = 1;
        block.get_field(egas_i)[c] = energy;
        block.get_field(tau_i)[c] = single_species ? 1 : 0;
    }

    int const c = hindex(H_BW, H_BW, H_BW);
    int const warm = c + H_DNX;
    if (!single_species) {
        // A warm control with half the mass in the driven core and envelope.
        block.get_field(spc_i)[warm] = 0.125;
        block.get_field(spc_i + 1)[warm] = 0.375;
        block.get_field(spc_i + 2)[warm] = 0.5;
        block.get_field(egas_i)[warm] += 1;
        block.get_field(tau_i)[warm] = 1;
    }

    constexpr real dt = 0.125;
    block.store();
    block.compute_sources(0, 0);
    block.next_u(0, 0, dt);
    if (single_species) {
        check_close(block.get_field(tau_i)[c], 1 + dt, "Single-species entropy source");
        check_close(block.get_field(egas_i)[c], 1 + grid::get_fgamma() * dt, "Single-species heating");
    } else {
        check_close(block.get_field(egas_i)[c], energy, "Cold WD gas energy");
        check_close(block.get_field(tau_i)[c], 0, "Cold WD entropy");
        check_close(block.get_field(tau_i)[warm], 1 + 0.5 * dt, "Mixture entropy source");
        check_close(block.get_field(egas_i)[warm], energy + 1 + 0.5 * grid::get_fgamma() * dt,
            "Mixture heating");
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
        std::string const test(argv[1]);
        opts().n_species = test == "entropy_single_species" ? 1 :
            (test == "dwd_translation" || test == "entropy_cold_wd" ? 5 : 2);
        opts().n_fields = spc_i + opts().n_species;
        opts().hydro = true;
        opts().gravity = opts().radiation = false;
        physcon().A = physcon().B = 1;
        grid::set_fgamma(5.0 / 3.0);
        if (test == "wd_floor") {
            test_wd_floor();
        } else if (test == "dwd_translation") {
            test_dwd_translation();
        } else if (test == "entropy_single_species" || test == "entropy_cold_wd") {
            test_entropy_driving(test == "entropy_single_species");
        } else if (test == "outflow") {
            test_outflow();
        } else {
            test_prolongation(test);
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

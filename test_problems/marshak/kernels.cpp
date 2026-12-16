// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include <hpx/hpx_init.hpp>
#include "octotiger/grid.hpp"
#include "octotiger/radiation/opacities.hpp"
#include "octotiger/radiation/transport.hpp"
#include "octotiger/unitiger/radiation/radiation_physics_impl.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace octotiger::radiation;
constexpr double poison = std::numeric_limits<double>::signaling_NaN();
constexpr int low = RAD_BW, high = RAD_BW + INX;
constexpr double dx = 0.125;
constexpr double c = 2.0;

template<class F>
double timed(int count, F&& f) {
    f();
    std::array<double, 5> samples;
    for (auto& us : samples) {
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < count; ++i) f();
        us = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - start).count() / count;
    }
    std::sort(samples.begin(), samples.end());
    return samples[2];
}

void compare(double got, double ref, double& max_scaled, const char* field,
             int test, int dim, int f, int q) {
    const double scaled = std::abs(got - ref) / (1. + std::abs(ref));
    if (!(scaled <= 2.e-12)) {
        std::cerr.precision(17);
        std::cerr << field << " case " << test << " axis " << dim << " field " << f
                  << " cell " << q << " got " << got << " expected " << ref << '\n';
        throw std::runtime_error("Radiation kernel mismatch");
    }
    max_scaled = std::max(max_scaled, scaled);
}

// Compare every active face, including those replaced by reflux in an
// AMR run. Poison unused outputs and unreadable depth halos deliberately.
void faces(const std::string& mode, int iterations) {
    using physics_type = radiation_physics<NDIM>;
    hydro_computer<NDIM, INX, physics_type> reference;
    hydro::state_type u(NRF);
    hydro::x_type x(NDIM);
    for (auto& field : u) field.reserve(RAD_N3);
    for (auto& axis : x) axis.reserve(RAD_N3);
    std::vector<double> tau;
    tau.reserve(RAD_N3);
    hydro::flux_type scalar(NDIM), actual(NDIM);
    transport_block b;
    b.dx = dx;
    b.c = c;
    physics_type::set_clight(c);
    for (int d = 0; d < NDIM; ++d) {
        scalar[d].resize(NRF);
        actual[d].resize(NRF);
        for (int f = 0; f < NRF; ++f) {
            scalar[d][f].assign(RAD_N3, poison);
            actual[d][f].assign(RAD_N3, poison);
            b.flux[d][f] = actual[d][f].data();
        }
    }
    for (int i = 0; i < RAD_NX; ++i)
        for (int j = 0; j < RAD_NX; ++j)
            for (int k = 0; k < RAD_NX; ++k) {
                x[0].push_back((i - low + 0.5) * dx);
                x[1].push_back((j - low - 2.5) * dx);
                x[2].push_back((k - low + 3.5) * dx);
                int ghosts = 0;
                bool far = false;
                for (auto n : {i, j, k}) {
                    ghosts += n < low || n >= high;
                    far |= n < low - 1 || n > high;
                }
                tau.push_back(ghosts > 1 || far ? poison :
                    ((i + j + k) % 3 == 0 ? 0.2 : 2. + i * j + k));
            }
    for (int d = 0; d < NDIM; ++d) b.x[d] = x[d].data();
    auto transport = simd_transport;
#ifdef OCTOTIGER_HAVE_RADIATION_CUDA
    if (mode == "cuda") transport = cuda_transport;
#endif
    double err = 0;
    for (int test = 0; test < 6; ++test) {
        for (auto& field : u) field.clear();
        for (int i = 0; i < RAD_NX; ++i)
            for (int j = 0; j < RAD_NX; ++j)
                for (int k = 0; k < RAD_NX; ++k) {
                    // Axis-aligned beam also tests zero wave gaps transversely.
                    double e = 39. / 32., fx = 0., fy = 0., fz = 0.;
                    if (test == 1) {
                        e = 1. + dx * i;
                        fx = 1.;
                    } else if (test == 2) {
                        fx = j == RAD_NX / 2 ? 0.99 : 0.;
                        fy = j < RAD_NX / 2 ? -0.99 : (fx ? 0. : 0.99);
                    } else if (test >= 3) {
                        e = 1.3 + 0.45 * std::sin(0.37 * i - j + 0.25 * k);
                        if (test == 4 && k < RAD_NX / 2) e *= 1.e-8;
                        fx = 0.11 * std::sin(i + 0.3 * k);
                        fy = 0.23 * std::cos(i - k - 0.1 * j);
                        fz = 0.41 * std::sin(0.7 * j - k);
                    }
                    u[0].push_back(e);
                    u[1].push_back(c * e * fx);
                    u[2].push_back(c * e * fy);
                    u[3].push_back(c * e * fz);
                }
        for (int f = 0; f < NRF; ++f) b.u[f] = u[f].data();
        b.omega = test >= 3 ? 0.17 : 0.;
        b.uniform_tau = test == 4 ? 1.e5 : 0.;
        b.tau = test == 5 ? tau.data() : nullptr;
        const auto baseline = [&] {
            const auto& q = reference.reconstruct(u, x, b.omega);
            reference.flux(u, q, scalar, x, b.omega, b.tau, b.uniform_tau);
        };
        baseline();
        for (auto& dir : actual)
            for (auto& field : dir) std::fill(field.begin(), field.end(), poison);
        transport(b);
#if !defined(OCTOTIGER_HAVE_FAST_FP) && !defined(__FAST_MATH__)
        // E = 39/32 distinguishes division from reciprocal multiplication
        // by one ulp even after the nine-point sum. Match the scalar
        // quadrature exactly here to catch drift in the DWD atmosphere.
        if (test == 0) {
            const auto r = rindex(low, low, low);
            for (int d = 0; d < NDIM; ++d)
                if (actual[d][d + 1][r] != scalar[d][d + 1][r])
                    throw std::runtime_error("Isotropic HLL pressure lost exact division");
        }
#endif
        for (int d = 0; d < NDIM; ++d)
            for (int f = 0; f < NRF; ++f)
                for (int i = low; i < high + (d == 0); ++i)
                    for (int j = low; j < high + (d == 1); ++j)
                        for (int k = low; k < high + (d == 2); ++k) {
                            const auto r = rindex(i, j, k);
                            compare(actual[d][f][r], scalar[d][f][r], err, "flux", test, d, f, r);
                        }
        if (test == 5 && iterations > 0) {
            const double old_time = timed(iterations, baseline);
            const double new_time = timed(iterations, [&] { transport(b); });
            std::cout << "PPM + HLL us/block scalar " << old_time << " " << mode
                      << " " << new_time << " speedup " << old_time / new_time << '\n';
        }
    }
    std::cout << mode << " face max scaled error " << err << '\n';
}

// Use the production material dispatch with a distribution of stiffness,
// velocities, energies and reduced fluxes. Compare intermediate gas too.
void sources(const std::string& mode, int iterations) {
    opts().problem = STAR;
    opts().eos = IDEAL;
    opts().code_to_g = opts().code_to_cm = opts().code_to_s = 1.;
    opts().n_species = 1;
    opts().n_fields = spc_i + 1;
    opts().atomic_mass = {2.};
    opts().atomic_number = {1.};
    opts().X = opts().Z = {0.};
    opts().dual_energy_sw2 = 0.1;
    physcon().c = c;
    physcon().sigma = 0.125;
    physcon().kb = 1.;
    physcon().mh = 2.;
    grid::set_fgamma(1.5);
    rad_grid scalar(dx), other(dx);
    hydro::state_type fields(spc_i + 1);
    auto& rho = fields[spc_i];
    using gas_state = std::array<std::vector<double>, 5>;
    gas_state initial, a, b;
    for (auto& field : initial) field.reserve(H_N3);
    rho.reserve(H_N3);
    for (int i = 0; i < H_N3; ++i) {
        const double den = 1. + (i % 11) / 8.;
        const double heat = 0.5 + (i % 31) / 16.;
        rho.push_back(den);
        initial[0].push_back(heat + 0.0007 * den);
        initial[1].push_back(std::pow(heat, 1. / 1.5));
        initial[2].push_back(0.01 * den);
        initial[3].push_back(-0.02 * den);
        initial[4].push_back(0.03 * den);
    }
    const double dt = 0.1 / (c * kappa_R(1., 1., 1., 0., 0.));
    for (auto* block : {&scalar, &other}) {
        block->compute_mmw(fields);
        for (int i = low; i < high; ++i)
            for (int j = low; j < high; ++j)
                for (int k = low; k < high; ++k) {
                    const double e = 0.25 + 0.01 * ((i * j + k) % 13);
                    const double f = k % 2 ? 0.86 : 0.;
                    block->set_field(e, 0, i, j, k);
                    block->set_field(f * e * c, 1, i, j, k);
                    block->set_field(0.21 * e * c, 2, i, j, k);
                    block->set_field(-0.19 * e * c, 3, i, j, k);
                }
        block->store();
    }
    const auto run = [&](rad_grid& block, gas_state& gas, const std::string& backend, int stage) {
        opts().rad_kernel = backend;
        if (!stage) {
            gas = initial;
            block.restore();
        }
        block.rad_imp(gas[0], gas[1], gas[2], gas[3], gas[4], rho,
                      stage ? dt * 0.5 : dt, !stage, stage);
    };
    double err = 0.;
    const auto check_states = [&](int stage) {
        for (int i = 0; i < INX; ++i)
            for (int j = 0; j < INX; ++j)
                for (int k = 0; k < INX; ++k) {
                    const auto h = hindex(i + H_BW, j + H_BW, k + H_BW);
                    for (int f = 0; f < 5; ++f)
                        compare(b[f][h], a[f][h], err, "gas", stage, 0, f, h);
                    for (int f = 0; f < NRF; ++f)
                        compare(other.get_field(f,i+low,j+low,k+low),
                            scalar.get_field(f,i+low,j+low,k+low), err, "moments", stage, 0, f, h);
                }
    };
    for (int stage : {0, 1}) {
        run(scalar, a, "scalar", stage);
        run(other, b, mode, stage);
        check_states(stage);
    }
    std::cout << mode << " source max scaled error " << err << '\n';
    if (iterations > 0) {
        const double old_time = timed(iterations, [&] { run(scalar, a, "scalar", 0); });
        const double new_time = timed(iterations, [&] { run(other, b, mode, 0); });
        std::cout << "Source + reset us/block scalar " << old_time << " " << mode
                  << " " << new_time << " speedup " << old_time / new_time << '\n';
    }

    // Exercise exceptional lanes through the actual batch dispatch. Use
    // static carbon in CGS and reuse the two blocks after timing.
    const double light = physcon().c = 2.99792458e10;
    physcon().sigma = 5.67051e-5;
    physcon().kb = 1.380658e-16;
    physcon().mh = 1.6733e-24;
    grid::set_fgamma(5./3.);
    opts().atomic_mass[0] = 12.;
    opts().atomic_number[0] = 6.;
    opts().Z[0] = 1.;
    const double gamma = grid::get_fgamma();
    const double warm = std::ldexp(light * light, -40);
    const auto lte = [=](double e) { return (4. * M_PI / light) * B_p(1., e, 12./7.); };
    const double eq = lte(warm);
    std::fill(rho.begin(), rho.end(), 1.);
    std::fill(initial[0].begin(), initial[0].end(), warm);
    std::fill(initial[1].begin(), initial[1].end(), std::pow(warm, 1./gamma));
    for (int f = 2; f < 5; ++f) std::fill(initial[f].begin(), initial[f].end(), 0.);
    const int h = hindex(H_BW, H_BW, H_BW);
    err = 0.;
    for (bool recoil : {true, false}) {
        // The over-streaming beam has an inadmissible zero-energy bracket
        // endpoint. In the cold case, LTE is below E0 / 2^104, beyond the
        // 96 bisections allowed in the batch. Both require scalar recovery.
        const double heat = recoil ? 27.7 : 1.e4;
        const double E0 = recoil ? 1.61e8 : 75.;
        const double F0 = recoil ? 1.002 * light * E0 : 0.;
        rho[h] = recoil ? 6.e-14 : 1.;
        initial[0][h] = heat;
        initial[1][h] = std::pow(heat, 1./gamma);
        const auto exchange = [&](rad_grid& block, gas_state& gas, const std::string& backend) {
            opts().rad_kernel = backend;
            gas = initial;
            block.compute_mmw(fields);
            for (int i = low; i < high; ++i)
                for (int j = low; j < high; ++j)
                    for (int k = low; k < high; ++k) {
                        // Adjacent lanes include equilibrium and a regular
                        // nonequilibrium solve in the same packet.
                        block.set_field(k == low + 2 ? 2. * eq : eq, 0, i, j, k);
                        for (int f = 1; f < NRF; ++f) block.set_field(0., f, i, j, k);
                    }
            block.set_field(E0, 0, low, low, low);
            block.set_field(F0, 1, low, low, low);
            block.rad_imp(gas[0], gas[1], gas[2], gas[3], gas[4], rho, recoil ? 0. : 2.5e-4);
        };
        exchange(scalar, a, "scalar");
        exchange(other, b, mode);
        check_states(recoil ? 2 : 3);
        const double E = other.get_field(0, low, low, low);
        const double F = other.get_field(1, low, low, low);
        if (!(std::abs(other.get_field(0, low, low, low + 1) / eq - 1.) < 1.e-13))
            throw std::runtime_error("Equilibrium lane changed during fallback");
        if (recoil) {
            const double work = 0.5 * b[2][h] * b[2][h] / rho[h];
            if (!(work > heat && std::abs(E0 - E - work) < 1.e-7 &&
                  std::abs(std::pow(b[1][h], gamma) - heat) < 1.e-7 &&
                  std::abs(b[0][h] - heat - work) < 1.e-7 &&
                  std::abs(F / (light * E) - 1.) < 1.e-14))
                throw std::runtime_error("Super-streaming beam lost recoil energy");
        } else {
            // The usual absolute tolerance alone would accept E=0 here.
            if (!(std::abs(E / lte(heat + E0) - 1.) < 1.e-12 &&
                  std::abs(b[0][h] + E - (heat + E0)) < 1.e-10 && F == 0.))
                throw std::runtime_error("Cold absorption lost the LTE remainder");
        }
    }
    std::cout << mode << " mixed source max scaled error " << err << '\n';
}
}

int hpx_main(int argc, char** argv) {
    int result = 0;
    try {
        if (argc < 2) throw std::invalid_argument("Expected simd or cuda");
        const std::string mode = argv[1];
        if (mode != "simd"
#ifdef OCTOTIGER_HAVE_RADIATION_CUDA
            && mode != "cuda"
#endif
        ) throw std::invalid_argument("Requested kernel unavailable");
        const int iterations = argc > 2 ? std::stoi(argv[2]) : 0;
        opts().radiation = opts().rad_implicit = true;
        opts().clight_retard = 1.;
        faces(mode, iterations);
        sources(mode, iterations);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        result = 1;
    }
    hpx::finalize();
    return result;
}
int main(int argc, char** argv) { return hpx::init(argc, argv); }

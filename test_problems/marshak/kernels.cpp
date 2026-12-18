// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include <hpx/hpx_init.hpp>
#include "octotiger/grid.hpp"
#include "octotiger/radiation/opacities.hpp"
#include "octotiger/radiation/transport.hpp"
#ifdef OCTOTIGER_HAVE_RADIATION_CUDA
#include "octotiger/radiation/source_solve.hpp"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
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

constexpr int plane_size = (INX + 1) * INX * INX;
constexpr int flux_size = NDIM * NRF * plane_size;

std::unique_ptr<double[]> storage(std::size_t count) {
    std::unique_ptr<double[]> data(new double[count]);
#ifndef NDEBUG
    std::fill_n(data.get(), count, poison);
#endif
    return data;
}

void set_flux(transport_block& b, double* data) {
    for (int d = 0; d < NDIM; ++d)
        for (int f = 0; f < NRF; ++f)
            b.flux[d][f] = data + (d * NRF + f) * plane_size;
}

void compare_faces(const transport_block& actual, const transport_block& ref,
                   double& err, const char* field, int test) {
    for (int d = 0; d < NDIM; ++d)
        for (int f = 0; f < NRF; ++f)
            for (int i = 0; i < INX + (d == 0); ++i)
                for (int j = 0; j < INX + (d == 1); ++j)
                    for (int k = 0; k < INX + (d == 2); ++k) {
                        const auto q = face_index(INX, d, i, j, k);
                        compare(actual.flux[d][f][q], ref.flux[d][f][q], err, field, test, d, f, q);
                    }
}

// Only the first face halo contains valid optical depths.
void fill_depths(double* tau, int slice) {
    for (int i = 0; i < RAD_NX; ++i)
        for (int j = 0; j < RAD_NX; ++j)
            for (int k = 0; k < RAD_NX; ++k) {
                int ghosts = 0;
                bool far = false;
                for (auto n : {i, j, k}) {
                    ghosts += n < low || n >= high;
                    far |= n < low - 1 || n > high;
                }
                tau[rindex(i, j, k)] = ghosts > 1 || far ? poison :
                    ((i + j + k + slice) % 3 == 0 ? 0.2 : 2. + i * j + k + slice);
            }
}

#ifdef OCTOTIGER_HAVE_RADIATION_CUDA
void batched_sources() {
    using namespace octotiger::radiation::source;
    constexpr int cells = INX * INX * INX;
    constexpr constants pc{4. * M_PI / c, 0.125 / M_PI, false};
    double err = 0.;
    // Grow one driver slot, then reuse it with a shorter field stride.
    for (int count : {1, 2, cuda_source_limit, 3}) {
        const auto batch = prepare_cuda(count, count == 1 ? 1 : 0);
        const int n = batch.stride;
        if (n != count * cells) throw std::runtime_error("Wrong CUDA source stride");
        const auto fill = [=](double* a, int stride, int block) {
            for (int q = 0; q < cells; ++q, ++a) {
                const double x = (q + 0.5) / cells + block + 0.125 * count;
                a[energy * stride] = 0.03 + 0.002 * x;
                a[fx * stride] = 0.001 * x;
                a[fy * stride] = -0.002;
                a[fz * stride] = 0.003;
                a[vx * stride] = 0.005;
                a[vy * stride] = -0.01;
                a[vz * stride] = 0.015;
                a[heat * stride] = 0.75 + 0.05 * x;
                a[kp * stride] = 0.1 * (block + 1);
                a[kf * stride] = 0.05 + 0.01 * x;
                a[density * stride] = 1. + 0.0625 * x;
                a[rhoc2 * stride] = a[density * stride] * c * c;
                a[temp * stride] = 1.;
            }
        };
        for (int b = 0; b < count; ++b) fill(batch.host + b * cells, n, b);
        solve_cuda(batch, pc);
        // Reuse one independent single-block workspace for all references.
        const auto ref = prepare_cuda();
        for (int b = 0; b < count; ++b) {
            fill(ref.host, cells, b);
            const double* actual = batch.host + b * cells;
            for (auto f : {heat, rhoc2})
                if (!std::equal(actual + f * n, actual + f * n + cells, ref.host + f * cells))
                    throw std::runtime_error("CUDA source overwrote retained host inputs");
            solve_cuda(ref, pc);
            for (int q = 0; q < cells; ++q)
                if (!(actual[new_energy * n + q] > 0. && actual[new_heat * n + q] > 0.))
                    throw std::runtime_error("Unexpected source retry in regular CUDA batch");
            for (int f = 0; f < outputs; ++f)
                for (int q = 0; q < cells; ++q)
                    compare(actual[f * n + q], ref.host[f * cells + q], err,
                            "source batch", count, b, f, q);
        }
    }
    std::cout << "cuda batch source max scaled error " << err << '\n';
}

void batched_faces(const transport_block& seed, double* reference, int iterations) {
    // Reuse the rotating block and one scalar output for all comparisons.
    constexpr int stride = (NRF + 1) * RAD_N3 + 2 * INX + flux_size;
    auto extra = storage((cuda_transport_limit - 1) * stride);
    transport_block blocks[cuda_transport_limit];
    const transport_block* batch[cuda_transport_limit];
    const double* depths[cuda_transport_limit];
    blocks[0] = seed;
    for (int s = 1; s < cuda_transport_limit; ++s) {
        auto& b = blocks[s];
        b = seed;
        b.omega = -0.025 * s;
        b.packet_speed += 0.125 * s;
        b.uniform_tau = 1. + s;
        double* p = extra.get() + (s - 1) * stride;
        for (int d = 0; d < 2; ++d, p += INX) {
            b.x[d] = p;
            for (int i = 0; i < INX; ++i) p[i] = seed.x[d][i] + (d ? -dx : dx) * s;
        }
        for (int f = 0; f < NRF; ++f, p += RAD_N3) {
            b.u[f] = p;
            for (int i = 0; i < RAD_N3; ++i) p[i] = (1. + 0.0625 * s) * seed.u[f][i];
        }
        b.tau = p;
        fill_depths(p, s);
        set_flux(b, p + RAD_N3);
    }
    for (int s = 0; s < cuda_transport_limit; ++s) {
        depths[s] = blocks[s].tau;
        batch[s] = &blocks[s];
    }

    double err = 0.;
    for (bool variable : {false, true}) {
        for (int count : {1, 2, 4, cuda_transport_limit, 3}) {
            for (int s = 0; s < count; ++s) {
                blocks[s].tau = variable ? depths[s] : nullptr;
                // Make a missing write detectable even after a larger batch.
                std::fill_n(blocks[s].flux[0][0], flux_size, poison);
            }
            // A partial launch must leave the next block untouched.
            constexpr double sentinel = std::numeric_limits<double>::max();
            if (count < cuda_transport_limit) blocks[count].flux[0][0][0] = sentinel;
            cuda_transport_batch(batch, count, count % 2);
            if (count < cuda_transport_limit && blocks[count].flux[0][0][0] != sentinel)
                throw std::runtime_error("CUDA wrote beyond the requested batch");
            for (int s = 0; s < count; ++s) {
                auto ref = blocks[s];
                set_flux(ref, reference);
                scalar_transport(ref);
                compare_faces(blocks[s], ref, err, variable ? "variable depth" : "uniform depth", s);
            }
            if (variable && iterations > 0 && count > 1 && count != 3) {
                const auto us = timed(iterations, [&] { cuda_transport_batch(batch, count); });
                std::cout << "cuda batch " << count << " PLM + HLL us/block " << us / count << '\n';
            }
        }
    }
    std::cout << "cuda batch face max scaled error " << err << '\n';
}
#endif

// Compare every active face, including those replaced by reflux in an AMR run.
void faces(const std::string& mode, int iterations) {
    hydro::state_type u(NRF);
    double x[2][INX];
    for (auto& field : u) field.reserve(RAD_N3);
    for (int i = 0; i < INX; ++i) {
        x[0][i] = (i + 0.5) * dx;
        x[1][i] = (i - 2.5) * dx;
    }
    auto tau = storage(RAD_N3);
    fill_depths(tau.get(), 0);
    auto scalar = storage(flux_size), actual = storage(flux_size);
    transport_block b;
    b.c = c;
    b.packet_speed = 1.25 * c;
    set_flux(b, actual.get());
    for (int d = 0; d < 2; ++d) b.x[d] = x[d];
    auto transport = simd_transport;
#ifdef OCTOTIGER_HAVE_RADIATION_CUDA
    if (mode == "cuda") transport = cuda_transport;
#endif
    transport_block ref;
    set_flux(ref, scalar.get());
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
        b.tau = test == 5 ? tau.get() : nullptr;
        for (int d = 0; d < 2; ++d) ref.x[d] = b.x[d];
        for (int f = 0; f < NRF; ++f) ref.u[f] = b.u[f];
        ref.omega = b.omega;
        ref.c = b.c;
        ref.packet_speed = b.packet_speed;
        ref.uniform_tau = b.uniform_tau;
        ref.tau = b.tau;
        const auto baseline = [&] { scalar_transport(ref); };
        baseline();
        std::fill_n(actual.get(), flux_size, poison);
        transport(b);
#if !defined(OCTOTIGER_HAVE_FAST_FP) && !defined(__FAST_MATH__)
        // E = 39/32 distinguishes division from reciprocal multiplication
        // by one ulp. Require the exact isotropic pressure flux here
        // to catch drift in the DWD atmosphere.
        if (test == 0) {
            for (int d = 0; d < NDIM; ++d) {
                const auto r = face_index(INX, d, 0, 0, 0);
                if (b.flux[d][d + 1][r] != 13. / 8. || ref.flux[d][d + 1][r] != 13. / 8.)
                    throw std::runtime_error("Isotropic HLL pressure lost exact division");
            }
        }
#endif
        compare_faces(b, ref, err, "flux", test);
        if (test == 5 && iterations > 0) {
            const double old_time = timed(iterations, baseline);
            const double new_time = timed(iterations, [&] { transport(b); });
            std::cout << "PLM + HLL us/block scalar " << old_time << " " << mode
                      << " " << new_time << " speedup " << old_time / new_time << '\n';
        }
    }
    std::cout << mode << " face max scaled error " << err << '\n';
#ifdef OCTOTIGER_HAVE_RADIATION_CUDA
    if (mode == "cuda") batched_faces(b, scalar.get(), iterations);
#endif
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
    for (bool beam : {true, false}) {
        // Mix a streaming cell with LTE lanes. In the cold case LTE
        // is below E0 / 2^104 and stresses the scalar retry.
        const double heat = beam ? 27.7 : 1.e4;
        const double E0 = beam ? 1.61e8 : 75.;
        const double F0 = beam ? light * E0 : 0.;
        rho[h] = beam ? 6.e-14 : 1.;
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
            block.rad_imp(gas[0], gas[1], gas[2], gas[3], gas[4], rho, beam ? 0. : 2.5e-4);
        };
        exchange(scalar, a, "scalar");
        exchange(other, b, mode);
        check_states(beam ? 2 : 3);
        const double E = other.get_field(0, low, low, low);
        const double F = other.get_field(1, low, low, low);
        if (!(std::abs(other.get_field(0, low, low, low + 1) / eq - 1.) < 1.e-13))
            throw std::runtime_error("Equilibrium lane changed during fallback");
        if (beam) {
            if (!(std::abs(E / E0 - 1.) < 1.e-14 && std::abs(F / F0 - 1.) < 1.e-14 &&
                  b[0][h] == heat && b[2][h] == 0.))
                throw std::runtime_error("Zero-duration beam exchange changed the state");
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
#ifdef OCTOTIGER_HAVE_RADIATION_CUDA
        if (mode == "cuda") batched_sources();
#endif
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        result = 1;
    }
    hpx::finalize();
    return result;
}
int main(int argc, char** argv) { return hpx::init(argc, argv); }

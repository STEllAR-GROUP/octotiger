//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

#include <boost/program_options.hpp>

#include "octotiger/debug.hpp"
#include "octotiger/unitiger/unitiger.hpp"
#include "octotiger/unitiger/convergence_report.hpp"
#include "octotiger/unitiger/carbuncle.hpp"
#include "octotiger/unitiger/hydro.hpp"
#include "octotiger/unitiger/hydro_impl/advance.hpp"
#include "octotiger/unitiger/hydro_impl/boundaries.hpp"
#include "octotiger/unitiger/reconstruction_flux.hpp"
#include "octotiger/unitiger/hydro_impl/output.hpp"

namespace {

template<int D, int N>
void run_test(typename physics<D>::test_type problem, double stop_time, bool create, bool compare,
        unitiger_riemann::solver selected, unitiger_reconstruction::scheme reconstruction,
        unitiger_time::integrator integrator, unitiger_reconstruction::simd_options simd) {
    using phys = physics<D>;
    using geo = cell_geometry<D, N>;
    hydro_computer<D, N, phys> computer;
    const auto nf = phys::field_count();
    computer.use_disc_detect(phys::rho_i);
    for (int s = 0; s < phys::get_n_species(); ++s) {
        computer.use_disc_detect(phys::spc_i + s);
    }

    hydro::state_type U(nf), U0;
    hydro::x_type X(D);
    computer.set_bc(phys{}.template initialize<N>(problem, U, X));
    computer.boundaries(U, X);

    // Dimension, field and cell are contiguous. flux() writes the active faces.
    using field = safe_real[geo::H_N3];
    std::unique_ptr<field[]> storage(new field[D * nf]);
    std::array<field*, D> F;
    for (int dim = 0; dim < D; ++dim) {
        F[dim] = storage.get() + dim * nf;
#ifndef NDEBUG
        for (int f = 0; f < nf; ++f) {
            std::fill_n(F[dim][f], geo::H_N3, std::numeric_limits<safe_real>::signaling_NaN());
        }
#endif
    }

    const auto name = phys::get_test_type_string(problem);
    const bool packed_faces = reconstruction != unitiger_reconstruction::scheme::legacy;
    unitiger_reconstruction::stage_capture<D> captured;
    const double cfl = unitiger_time::full_step_cfl(integrator, 0.4 / D);
    constexpr double omega = 0.0;
    const double dx = X[0][geo::H_DNX] - X[0][0];
    const auto start = std::time(nullptr);
    double t = 0.0;
    int iter = 0, output = 0;
    computer.output(U, X, output++, t);
    const int stages = unitiger_time::stages(integrator);
    while (t < stop_time) {
        if (stages > 1) U0 = U;
        double dt = 0.0;
        for (int stage = 0; stage < stages; ++stage) {
            auto* capture = (create || compare) && stage == stages-1 ? &captured : nullptr;
            const double speed = unitiger_reconstruction::stage_flux(
                reconstruction, selected, computer, U, F, X, omega, nullptr, capture, simd).a;
            if (!(speed > 0.0) || !std::isfinite(speed)) {
                throw std::runtime_error("Invalid maximum hydro wave speed");
            }
            if (stage == 0) {
                dt = std::min(cfl * dx / speed, stop_time - t);
                if (!(t + dt > t)) throw std::runtime_error("Hydro timestep does not advance time");
            }
            computer.advance(U0, U, F, X, dx, dt, unitiger_time::coefficients(integrator, stage), omega);
            computer.boundaries(U, X);
        }
        computer.post_process(U, X, dx);
        computer.boundaries(U, X);

        const double previous_time = t;
        t += dt;
        ++iter;
        if (t >= stop_time || std::floor(t * 100) != std::floor(previous_time * 100)) {
            computer.output(U, X, output++, t);
        }
        std::printf("%d %e %e\n", iter, t, dt);
        if (create || compare) {
            unitiger_io::stage_reference(computer, U, *captured.traces, F, nf, iter, name, packed_faces, create);
            if (t >= stop_time) {
                unitiger_io::stage_reference(computer, U, *captured.traces, F, nf, -1, name, packed_faces, create);
            }
        }
    }
    std::ofstream timing("time.dat");
    timing << N << ' ' << std::time(nullptr) - start << '\n';
    timing.close();
    if (!timing) {
        throw std::runtime_error("Could not write time.dat");
    }
    if (compare) {
        std::cout << "Final " << name << " tests are OK!!\n";
    }
}

} // namespace

int main(int argc, char* argv[]) {
    octotiger::debug::stacktrace_handler stacktrace;
    stacktrace.install();

    try {
        namespace po = boost::program_options;
        std::string problem, riemann, reconstruction_name, integrator_name, eos_name;
        std::string width_name, layout_name;
        po::options_description options("Options");
        options.add_options()
            ("help,h", "Show this help")
            ("problem", po::value(&problem)->default_value("kepler"), "kepler, contact, kh, blast (2D, 64x64), carbuncle (2D Mach 8 shock), or sod (3D, 8x8x8)")
            ("reconstruction", po::value(&reconstruction_name)->default_value("weno3"), "weno4 (CWENO4), weno3 (CWENO3), weno2 (minmod), weno1 (piecewise constant), or legacy (PPM)")
            ("time_integrator", po::value(&integrator_name)->default_value("rk3"), "rk4 (ten-stage SSP), rk3 or rk2 (Shu-Osher TVD), or rk1 (forward Euler)")
            ("hllc-layout", po::value(&layout_name)->default_value("auto"), "3D HLLC quadrature: auto (native SIMD), face4 (one face), or faces (two adjacent faces)")
            ("simd-width", po::value(&width_name)->default_value("auto"), "3D CWENO donor cells per batch (auto, 1, 2, 4 or 8)")
            ("riemann", po::value(&riemann)->default_value("hllc"), "Riemann solver: hllc, hllc-shock or legacy")
            ("eos", po::value(&eos_name)->default_value("ideal"), "EOS for convergence studies: ideal, wd (cold white dwarf), or ipr (ideal gas plus radiation)")
            ("convergence", "Run all four convergence studies (also: unitiger convergence)")
            ("contact-discontinuity", "Measure convergence of a subsonically advected density jump")
            ("contact-wave", "Measure convergence of a smooth subsonic density wave")
            ("sod-convergence", "Measure 1D shock tube convergence against exact Sod cell averages (also: unitiger sod-convergence)")
            ("mms", "Measure manufactured-solution convergence on 8, 16 and 32 cubed grids (also: unitiger mms)")
            ("stop-time", po::value<double>()->default_value(unitiger_convergence::final_time), "Final simulation time for ordinary runs")
            ("create,C", "Write U, Q and F regression references for every step and the final state")
            ("compare", "Require matching references for every step and the final state");
        po::positional_options_description positional;
        positional.add("problem", 1);
        po::variables_map args;
        po::store(po::command_line_parser(argc, argv).options(options).positional(positional)
            .style(po::command_line_style::default_style & ~po::command_line_style::allow_guessing)
            .run(), args);
        if (args.count("help")) {
            std::cout << "Usage: unitiger [PROBLEM] [options]\n\n" << options << '\n';
            return EXIT_SUCCESS;
        }
        po::notify(args);
        const double stop_time = args["stop-time"].as<double>();
        const auto reconstruction = unitiger_reconstruction::parse_scheme(reconstruction_name);
        if (width_name != "auto" && width_name != "1" && width_name != "2" && width_name != "4" && width_name != "8")
            throw std::invalid_argument("SIMD width must be auto, 1, 2, 4 or 8");
        const int width = width_name == "auto" ? 0 : std::stoi(width_name);
        const auto simd = unitiger_reconstruction::resolve_simd(reconstruction, width,
            unitiger_reconstruction::parse_layout(layout_name));

        using unitiger_time::integrator;
        integrator time_method;
        if (integrator_name == "rk4") time_method = integrator::rk4;
        else if (integrator_name == "rk3") time_method = integrator::rk3;
        else if (integrator_name == "rk2") time_method = integrator::rk2;
        else if (integrator_name == "rk1") time_method = integrator::rk1;
        else throw std::invalid_argument("Unknown time integrator: " + integrator_name + " (use rk4, rk3, rk2 or rk1)");
        using unitiger_riemann::solver;
        solver selected;
        if (riemann == "hllc") selected = solver::hllc;
        else if (riemann == "hllc-shock") selected = solver::hllc_shock;
        else if (riemann == "legacy") selected = solver::legacy;
        else throw std::invalid_argument("Unknown Riemann solver: " + riemann + " (use hllc, hllc-shock or legacy)");
        if (!(stop_time > 0.0) || !std::isfinite(stop_time)) {
            throw std::invalid_argument("--stop-time must be positive and finite");
        }
        const bool create = args.count("create"), compare = args.count("compare");
        if (create && compare) {
            throw std::invalid_argument("Choose one of --create and --compare");
        }
        // Study flags are aliases for the positional problem names.
        bool selected_by_name = !args["problem"].defaulted();
        const auto select_study = [&](const char* command) {
            if (!args.count(command)) return;
            if (selected_by_name && problem != command)
                throw std::invalid_argument("Choose a single problem or convergence study");
            problem = command;
            selected_by_name = true;
        };
        select_study("convergence");
        for (const auto& study : unitiger_convergence::studies) select_study(study.command);
        auto eos = unitiger_mms::material::ideal;
        if (eos_name == "wd") eos = unitiger_mms::material::wd;
        else if (eos_name == "ipr") eos = unitiger_mms::material::ipr;
        else if (eos_name != "ideal") throw std::invalid_argument("Unknown EOS: " + eos_name + " (use ideal, wd or ipr)");
        const bool suite = problem == "convergence";
        bool ran_study = false;
        for (const auto& study : unitiger_convergence::studies) {
            if (!suite && problem != study.command) continue;
            if (create || compare || !args["stop-time"].defaulted())
                throw std::invalid_argument(problem + " sets its own final time and uses an analytic reference");
            unitiger_convergence::run(study, selected, reconstruction, time_method, simd, eos);
            ran_study = true;
        }
        if (ran_study) return EXIT_SUCCESS;
        if (eos != unitiger_mms::material::ideal)
            throw std::invalid_argument("Choose a convergence study for nonideal Unitiger hydro (e.g. sod-convergence --eos=" + eos_name + ")");
        std::srand(123);
        if (problem == "carbuncle") {
            const double end = args["stop-time"].defaulted() ? unitiger_carbuncle::default_stop_time : stop_time;
            unitiger_carbuncle::run(reconstruction, selected, time_method, end, 0,
                unitiger_carbuncle::default_seed, true, create, compare);
        } else if (problem == "sod") {
            if ((reconstruction == unitiger_reconstruction::scheme::weno3 ||
                    reconstruction == unitiger_reconstruction::scheme::weno4) && selected != solver::legacy)
                std::cout << "CWENO SIMD width " << simd.width << ", HLLC layout "
                          << unitiger_reconstruction::name(simd.layout) << '\n';
            run_test<3, 8>(physics<3>::SOD, stop_time, create, compare, selected, reconstruction, time_method, simd);
        } else {
            using phys = physics<2>;
            phys::test_type test;
            if (problem == "kepler") test = phys::KEPLER;
            else if (problem == "contact") test = phys::CONTACT;
            else if (problem == "kh") test = phys::KH;
            else if (problem == "blast") test = phys::BLAST;
            else throw std::invalid_argument("Unknown Unitiger problem: " + problem + " (see --help for supported names)");
            run_test<2, 64>(test, stop_time, create, compare, selected, reconstruction, time_method, simd);
        }
    } catch (const std::exception& e) {
        std::cerr << "unitiger: " << e.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

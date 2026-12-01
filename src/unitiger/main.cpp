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
#include "octotiger/unitiger/hydro.hpp"
#include "octotiger/unitiger/hydro_impl/advance.hpp"
#include "octotiger/unitiger/hydro_impl/boundaries.hpp"
#include "octotiger/unitiger/riemann_flux.hpp"
#include "octotiger/unitiger/hydro_impl/output.hpp"
#include "octotiger/unitiger/hydro_impl/reconstruct.hpp"

namespace {

template<int D, int N>
void run_test(typename physics<D>::test_type problem, double stop_time, bool create, bool compare,
        unitiger_riemann::solver selected) {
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
    auto reference = [&](int step, const hydro::recon_type<D>& Q) {
        if (create) {
            computer.outputU(U, step, name);
            computer.outputQ(Q, step, name);
            computer.outputF(F, step, name);
        } else if (compare) {
            if (computer.compareU(U, step, name) != 1 || computer.compareQ(Q, step, name) != 1 ||
                computer.compareF(F, step, name) != 1) {
                throw std::runtime_error("Missing or mismatched " + name + " reference at " +
                    (step < 0 ? std::string("final state") : "step " + std::to_string(step)));
            }
        }
    };

    constexpr double cfl = 0.4 / D;
    constexpr double omega = 0.0;
    const double dx = X[0][geo::H_DNX] - X[0][0];
    const auto start = std::time(nullptr);
    double t = 0.0;
    int iter = 0, output = 0;
    computer.output(U, X, output++, t);
    while (t < stop_time) {
        U0 = U;
        const auto& q1 = computer.reconstruct(U, X, omega);
        const double speed = unitiger_riemann::flux(selected, computer, U, q1, F, X, omega).a;
        if (!(speed > 0.0) || !std::isfinite(speed)) {
            throw std::runtime_error("Invalid maximum hydro wave speed");
        }
        const double dt = std::min(cfl * dx / speed, stop_time - t);
        if (!(t + dt > t)) {
            throw std::runtime_error("Hydro timestep does not advance time");
        }
        computer.advance(U0, U, F, X, dx, dt, 1.0, omega);
        computer.boundaries(U, X);

        const auto& q2 = computer.reconstruct(U, X, omega);
        unitiger_riemann::flux(selected, computer, U, q2, F, X, omega);
        computer.advance(U0, U, F, X, dx, dt, 0.5, omega);
        computer.boundaries(U, X);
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
            reference(iter, q2);
            if (t >= stop_time) {
                reference(-1, q2);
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
        std::string problem, riemann;
        double stop_time;
        po::options_description options("Options");
        options.add_options()
            ("help,h", "Show this help")
            ("problem", po::value(&problem)->default_value("kepler"), "kepler, contact, kh, blast (2D, 64x64), or sod (3D, 8x8x8)")
            ("riemann", po::value(&riemann)->default_value("hllc"), "Riemann solver: hllc or legacy")
            ("sod-convergence", "Measure 1D shock tube convergence against exact Sod cell averages (also: unitiger sod-convergence)")
            ("mms", "Measure manufactured-solution convergence on 8, 16 and 32 cubed grids (also: unitiger mms)")
            ("stop-time", po::value(&stop_time)->default_value(1.0), "Final simulation time")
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
        using unitiger_riemann::solver;
        if (riemann != "hllc" && riemann != "legacy") {
            throw std::invalid_argument("Unknown Riemann solver: " + riemann + " (use hllc or legacy)");
        }
        const auto selected = riemann == "hllc" ? solver::hllc : solver::legacy;
        if (!(stop_time > 0.0) || !std::isfinite(stop_time)) {
            throw std::invalid_argument("--stop-time must be positive and finite");
        }
        const bool create = args.count("create"), compare = args.count("compare");
        if (create && compare) {
            throw std::invalid_argument("Choose one of --create and --compare");
        }
        const bool mms = args.count("mms") || problem == "mms";
        const bool sod_study = args.count("sod-convergence") || problem == "sod-convergence";
        if (mms || sod_study) {
            const std::string study_name = mms ? "mms" : "sod-convergence";
            if ((mms && sod_study) || (!args["problem"].defaulted() && problem != study_name)) {
                throw std::invalid_argument("Choose a single problem or convergence study");
            }
            if (create || compare || !args["stop-time"].defaulted()) {
                throw std::invalid_argument(study_name + " sets its own final time and uses an analytic reference");
            }
            using unitiger_convergence::study;
            unitiger_convergence::run(mms ? study::mms : study::sod, selected);
            return EXIT_SUCCESS;
        }
        std::srand(123);
        if (problem == "sod") {
            run_test<3, 8>(physics<3>::SOD, stop_time, create, compare, selected);
        } else {
            using phys = physics<2>;
            phys::test_type test;
            if (problem == "kepler") test = phys::KEPLER;
            else if (problem == "contact") test = phys::CONTACT;
            else if (problem == "kh") test = phys::KH;
            else if (problem == "blast") test = phys::BLAST;
            else throw std::invalid_argument("Unknown Unitiger problem: " + problem + " (see --help for supported names)");
            run_test<2, 64>(test, stop_time, create, compare, selected);
        }
    } catch (const std::exception& e) {
        std::cerr << "unitiger: " << e.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

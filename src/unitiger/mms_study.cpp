// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/unitiger/convergence_report.hpp"
#include "octotiger/unitiger/mms_study.hpp"
#include "octotiger/unitiger/mms_profile.hpp"
#include "octotiger/unitiger/mms_solver.hpp"

#include <fftw3.h>

#include <chrono>
#include <future>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace unitiger_mms {
namespace {
using clock_type = std::chrono::steady_clock;

void write_grid(std::ostream& out, const grid_result& row, const grid_result* previous, double total_seconds,
        unitiger_riemann::solver selected) {
    out << "\nGrid " << row.n << "^3, " << row.steps << " steps, final time "
        << std::defaultfloat << std::setprecision(17) << row.final_time << "\n"
        << std::fixed << std::setprecision(3) << "Evolution " << row.seconds
        << " s (reconstruction + flux " << row.hydro_seconds << " s), total " << total_seconds << " s, ";
    const double cell_steps = static_cast<double>(row.n) * row.n * row.n * row.steps;
    out << std::setprecision(0) << cell_steps / row.seconds << " cell-steps/s\n";
    if (selected != unitiger_riemann::solver::legacy) {
        out << "Fallbacks at face quadrature points: HLL " << row.fallbacks.hll
            << ", exact " << row.fallbacks.exact << "\n";
    }
    constexpr const char* names[] = {"density", "momentum x", "momentum y", "momentum z",
        "momentum vector", "total gas energy"};
    unitiger_convergence::write_error_table(out, names, row.errors.data(),
        previous ? previous->errors.data() : nullptr, row.errors.size());
}
} // namespace

void run_study(unitiger_riemann::solver selected, unitiger_reconstruction::scheme reconstruction,
        unitiger_time::integrator integrator, std::ostream& out, unitiger_reconstruction::simd_options simd, material eos) {
    out << fftw_version << "\n" << profile_description(eos) << "\n"
        << "Periodic unit cube, uniform finite-volume cells.\n"
        << "Each grid clips its final step to t=" << unitiger_convergence::final_time << ".\n"
        << "Momentum vector uses Euclidean length per cell.\n"
        << "Evolution measures wall time for advancing all stages including the manufactured forcing.\n"
        << "Total includes setup and final error measurement. One cell-step uses " << unitiger_time::stages(integrator)
        << (unitiger_time::stages(integrator) == 1 ? " RK stage.\n" : " RK stages.\n")
        << std::flush;

    grid_result previous{};
    for (const int n : {8, 16, 32}) {
        std::cout << "Starting " << n << "^3" << std::endl;
        const auto start = clock_type::now();
        // Legacy hydro keeps reconstruction buffers in thread-local storage.
        // Join each worker before starting the next grid to reclaim those buffers.
        const auto result = std::async(std::launch::async, run_grid, n, unitiger_convergence::final_time,
            selected, reconstruction, integrator, simd, eos).get();
        const double elapsed = std::chrono::duration<double>(clock_type::now() - start).count();
        if (result.final_time != unitiger_convergence::final_time || result.steps <= 0 ||
                !(result.seconds >= result.hydro_seconds && result.hydro_seconds > 0.0)) {
            throw std::runtime_error("Invalid MMS grid time or step count");
        }
        write_grid(out, result, n == 8 ? nullptr : &previous, elapsed, selected);
        out.flush();
        std::cout << "Completed " << n << "^3 in " << elapsed << " s (" << result.steps
                  << " steps, t=" << std::setprecision(12) << result.final_time << ")" << std::endl;
        previous = result;
    }
}

} // namespace unitiger_mms

// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/unitiger/mms_study.hpp"
#include "octotiger/unitiger/mms_profile.hpp"
#include "octotiger/unitiger/mms_solver.hpp"
#include "unitiger_revision.hpp"

#include <fftw3.h>

#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>

namespace unitiger_mms {
namespace {

using clock_type = std::chrono::steady_clock;
using file_ptr = std::unique_ptr<FILE, decltype(&std::fclose)>;

void append(FILE* file, const std::string& text) {
    if (std::fwrite(text.data(), 1, text.size(), file) != text.size() || std::fflush(file) != 0) {
        throw std::runtime_error("Cannot write the Unitiger MMS report");
    }
}

std::string timestamp(const std::tm& time, const char* format) {
    std::ostringstream out;
    out << std::put_time(&time, format);
    return out.str();
}

file_ptr open_report(const std::tm& time, std::string& filename) {
    const auto stem = "unitiger-mms-" + timestamp(time, "%Y-%m-%d_%H%M%S");
    for (unsigned suffix = 0; ; ++suffix) {
        filename = stem + (suffix ? "-" + std::to_string(suffix) : "") + ".txt";
        if (auto* file = std::fopen(filename.c_str(), "wx")) {
            return file_ptr(file, &std::fclose);
        }
        if (errno != EEXIST) {
            throw std::runtime_error("Cannot create " + filename);
        }
    }
}

#ifdef __linux__
std::string proc_value(const char* filename, const std::string& key) {
    std::ifstream input(filename);
    std::string line;
    while (std::getline(input, line)) {
        const auto colon = line.find(':');
        if (colon != std::string::npos && line.substr(0, line.find_first_of("\t:")) == key) {
            const auto value = line.find_first_not_of(" \t", colon + 1);
            if (value != std::string::npos) return line.substr(value);
        }
    }
    return "unknown";
}
#endif

std::string grid_table(const grid_result& row, const grid_result* previous, double total_seconds,
        unitiger_riemann::solver selected) {
    std::ostringstream out;
    out << "\nGrid " << row.n << "^3, " << row.steps << " steps, final time "
        << std::setprecision(17) << row.final_time << "\n"
        << std::fixed << std::setprecision(3) << "Evolution " << row.seconds
        << " s (reconstruction + flux " << row.hydro_seconds << " s), total " << total_seconds << " s, ";
    const double cell_steps = static_cast<double>(row.n) * row.n * row.n * row.steps;
    out << std::setprecision(0) << cell_steps / row.seconds << " cell-steps/s\n";
    if (selected == unitiger_riemann::solver::hllc) {
        out << "Fallbacks at face quadrature points: HLL " << row.fallbacks.hll
            << ", exact " << row.fallbacks.exact << "\n";
    }
    out << "Field              abs L1       abs L2       rel L1       rel L2"
        << "   p(abs L1) p(abs L2) p(rel L1) p(rel L2)\n";
    constexpr const char* names[] = {"density", "momentum x", "momentum y", "momentum z",
        "momentum vector", "total gas energy"};
    const auto norms = [](const error_norms& error) {
        return std::array<double, 4>{error.l1, error.l2, error.relative_l1, error.relative_l2};
    };
    for (std::size_t f = 0; f < row.errors.size(); ++f) {
        out << std::left << std::setw(16) << names[f] << std::right << std::scientific << std::setprecision(5);
        const auto values = norms(row.errors[f]);
        for (double value : values) {
            if (!std::isfinite(value) || value < 0.0) {
                throw std::runtime_error("Invalid MMS error for " + std::string(names[f]));
            }
            out << std::setw(13) << value;
        }
        out << std::fixed << std::setprecision(3);
        for (std::size_t i = 0; i < values.size(); ++i) {
            const double coarse = previous ? norms(previous->errors[f])[i] : 0.0;
            if (coarse > 0.0 && values[i] > 0.0) {
                out << std::setw(10) << std::log2(coarse / values[i]);
            } else {
                out << std::setw(10) << "-";
            }
        }
        out << '\n';
    }
    return out.str();
}

} // namespace

void run_study(unitiger_riemann::solver selected) {
    const auto now = std::time(nullptr);
    const std::tm local = *std::localtime(&now);
    std::string filename;
    auto report = open_report(local, filename);
    std::cout << "Writing " << filename << std::endl;
    std::ostringstream intro;
    intro << "Unitiger manufactured-solution convergence study\n"
          << "Started " << timestamp(local, "%Y-%m-%d %H:%M:%S %Z") << "\n"
          << "Git revision " << UNITIGER_GIT_REVISION << "\n"
          << "Serial CPU hydro, one thread, " << fftw_version << "\n";
#ifdef __linux__
    intro << "CPU " << proc_value("/proc/cpuinfo", "model name")
          << ", allowed logical CPUs " << proc_value("/proc/self/status", "Cpus_allowed_list") << "\n";
#endif
    intro << profile_description() << "\n"
          << "Periodic unit cube, uniform finite-volume cells. Unitiger PPM reconstruction.\n"
          << "Riemann solver: " << unitiger_riemann::name(selected)
          << (selected == unitiger_riemann::solver::hllc
              ? " (full Davis speeds; HLL then exact fallback). Energy flux includes mass flux times potential.\n"
              : " (original two-wave flux). Gas energy flux is (E+p)*v.\n")
          << "SSP/TVD RK3, CFL = 1/6, dt = dx / (6 * maximum face wave speed).\n"
          << "48 coarse steps set the target time. The final step on each finer grid is clipped to that time.\n"
          << "Absolute L1 = sum(volume * |error|), L2 = sqrt(sum(volume * |error|^2)).\n"
          << "Relative errors divide by the corresponding exact norm on the same grid.\n"
          << "Momentum vector uses Euclidean length per cell. Orders p = log2(coarse error / fine error).\n"
          << "Evolution measures wall time for advancing all stages including the manufactured forcing.\n"
          << "Total includes setup and final error measurement. One cell-step is three RK stages.\n";
    append(report.get(), intro.str());

    double target = 0.0;
    grid_result previous{};
    for (const int n : {8, 16, 32}) {
        std::cout << "Starting " << n << "^3" << std::endl;
        const auto start = clock_type::now();
        // Legacy hydro keeps reconstruction buffers in thread-local storage.
        // Join each worker before starting the next grid to reclaim those buffers.
        const auto result = std::async(std::launch::async, run_grid, n, target, selected).get();
        const double elapsed = std::chrono::duration<double>(clock_type::now() - start).count();
        if (n == 8) {
            target = result.final_time;
        }
        if (result.final_time != target || !(target > 0.0) || !std::isfinite(target) ||
                !(result.seconds >= result.hydro_seconds && result.hydro_seconds > 0.0) || (n == 8 && result.steps != 48)) {
            throw std::runtime_error("Invalid MMS grid time or step count");
        }
        append(report.get(), grid_table(result, n == 8 ? nullptr : &previous, elapsed, selected));
        std::cout << "Completed " << n << "^3 in " << elapsed << " s (" << result.steps
                  << " steps, t=" << std::setprecision(12) << result.final_time << ")" << std::endl;
        previous = result;
    }
    append(report.get(), "\nStudy complete.\n");
    if (std::fclose(report.release()) != 0) {
        throw std::runtime_error("Cannot finish " + filename);
    }
}

} // namespace unitiger_mms

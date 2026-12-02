// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/unitiger/convergence_report.hpp"
#include "octotiger/unitiger/mms_study.hpp"
#include "octotiger/unitiger/sod_convergence.hpp"
#include "unitiger_revision.hpp"

#include <array>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace unitiger_convergence {
namespace {

std::string timestamp(const std::tm& time, const char* format) {
    std::ostringstream out;
    out << std::put_time(&time, format);
    return out.str();
}

const char* reconstruction_description(unitiger_reconstruction::scheme reconstruction, bool three_dimensions) {
    using unitiger_reconstruction::scheme;
    switch (reconstruction) {
    case scheme::legacy: return "PPM";
    case scheme::weno4: return three_dimensions ? "33-cell CWENO4, four Gauss points per face"
                                               : "5-cell CWENO4, one point per face";
    case scheme::weno3: return three_dimensions ? "15-cell CWENO3, four Gauss points per face"
                                               : "1D CWENO3, one point per face";
    case scheme::weno2: return "piecewise linear, primitive-variable minmod theta=4/3, one point at each face center";
    case scheme::weno1: return "piecewise constant, one point at each face center";
    }
    throw std::invalid_argument("Unknown reconstruction");
}

std::string reserve_filename(const std::tm& time, const char* name) {
    const auto stem = std::string("unitiger-") + name + "-" + timestamp(time, "%Y-%m-%d_%H%M%S");
    for (unsigned suffix = 0; ; ++suffix) {
        const auto filename = stem + (suffix ? "-" + std::to_string(suffix) : "") + ".txt";
        if (auto* file = std::fopen(filename.c_str(), "wx")) {
            if (std::fclose(file) != 0) throw std::runtime_error("Cannot close " + filename);
            return filename;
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

} // namespace

void write_error_table(std::ostream& out, const char* const* labels, const error_norms* errors,
        const error_norms* previous, std::size_t count) {
    constexpr std::array<const char*, 6> labels_norm = {"abs L1", "abs L2", "abs Linf", "rel L1", "rel L2", "rel Linf"};
    out << std::left << std::setw(16) << "Field" << std::right;
    for (const char* label : labels_norm) out << std::setw(13) << label;
    for (const char* label : labels_norm) out << std::setw(13) << (std::string("p(") + label + ")");
    out << '\n';
    const auto norms = [](const error_norms& error) {
        return std::array<double, 6>{error.l1, error.l2, error.linf,
            error.relative_l1, error.relative_l2, error.relative_linf};
    };
    for (std::size_t f = 0; f < count; ++f) {
        out << std::left << std::setw(16) << labels[f] << std::right << std::scientific << std::setprecision(5);
        const auto values = norms(errors[f]);
        for (double value : values) {
            if (!std::isfinite(value) || value < 0.0) {
                throw std::runtime_error("Invalid convergence error for " + std::string(labels[f]));
            }
            out << std::setw(13) << value;
        }
        out << std::fixed << std::setprecision(3);
        for (std::size_t i = 0; i < values.size(); ++i) {
            const double coarse = previous ? norms(previous[f])[i] : 0.0;
            if (coarse > 0.0 && values[i] > 0.0) {
                out << std::setw(13) << std::log2(coarse / values[i]);
            } else {
                out << std::setw(13) << "-";
            }
        }
        out << '\n';
    }
}

void run(const study_info& info, unitiger_riemann::solver selected, unitiger_reconstruction::scheme reconstruction,
        unitiger_time::integrator integrator, unitiger_reconstruction::simd_options simd, unitiger_mms::material eos) {
    simd = unitiger_reconstruction::resolve_simd(reconstruction, simd.width, simd.layout);
    const auto now = std::time(nullptr);
    const std::tm local = *std::localtime(&now);
    const bool mms = info.experiment == study::mms;
    const auto filename = reserve_filename(local, info.command);
    std::ofstream out(filename, std::ios::app);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    std::cout << "Writing " << filename << std::endl;
    out << "Unitiger " << info.title << " convergence study\n"
        << "Started " << timestamp(local, "%Y-%m-%d %H:%M:%S %Z") << "\n"
        << "Git revision " << UNITIGER_GIT_REVISION << "\n"
        << "Serial CPU hydro, one thread\n";
#ifdef __linux__
    out << "CPU " << proc_value("/proc/cpuinfo", "model name")
        << ", allowed logical CPUs " << proc_value("/proc/self/status", "Cpus_allowed_list") << "\n";
#endif
    out << "Reconstruction: " << unitiger_reconstruction::name(reconstruction)
        << " (" << reconstruction_description(reconstruction, mms) << ")\n"
        << "Time integrator: " << unitiger_time::name(integrator) << " ("
        << unitiger_time::description(integrator) << ")\n"
        << "3D CWENO/HLLC SIMD width: " << simd.width << "\n"
        << "HLLC SIMD layout: " << unitiger_reconstruction::name(simd.layout) << "\n"
        << "Full-step CFL = " << std::setprecision(17) << unitiger_time::full_step_cfl(integrator, rk3_cfl)
        << " (RK3 baseline 1/6, SSP coefficient " << unitiger_time::ssp_coefficient(integrator) << ").\n"
        << "Riemann solver: " << unitiger_riemann::name(selected)
        << (selected != unitiger_riemann::solver::legacy
            ? " (full Davis speeds; HLL then exact fallback). Energy flux includes mass flux times potential.\n"
            : " (original two-wave flux).\n")
        << "Absolute L1 = sum(volume * |error|), L2 = sqrt(sum(volume * |error|^2)), Linf = max over cells of |error|.\n"
        << "Relative errors divide by the corresponding exact norm on the same grid.\n"
        << "Orders p = log2(coarse error / fine error).\n";
    if (mms) unitiger_mms::run_study(selected, reconstruction, integrator, out, simd, eos);
    else unitiger_sod::run_study(info.experiment, selected, reconstruction, integrator, out, eos);
    out << "\nStudy complete.\n";
    out.close();
}

} // namespace unitiger_convergence

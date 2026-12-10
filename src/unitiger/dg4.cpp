#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "octotiger/unitiger/dg4_step.hpp"

namespace unitiger_dg4 {
namespace {

    struct Run
    {
        int cells = 8;
        double stop = 0.1;
        double cfl = 0.8;
        double gamma = 1.4;
        std::string problem = "sod";
        std::string output;
    };

    constexpr double pi = 3.14159265358979323846;
    constexpr std::array<double, 3> velocity{{0.3, -0.2, 0.4}};

    double density_wave(double phase) {
        return 1. + 0.2 * std::sin(2. * pi * phase);
    }

    std::vector<Modal> initialize(Run const &run) {
        size_t const n = run.cells;
        if (n > std::vector<Modal>().max_size() / n / n) {
            throw std::length_error("DG mesh exceeds addressable storage");
        }
        std::vector<Modal> cells(n * n * n);
        for (size_t cell = 0; cell < cells.size(); ++cell) {
            size_t const x = cell % n;
            size_t const y = cell / n % n;
            size_t const z = cell / n / n;
            if (run.problem == "sod") {
                // Exact volume fraction of the left state, including an odd grid's cut cell.
                double const fraction = std::clamp(0.5 * n - x, 0., 1.);
                cells[cell][0] = conserved(
                    {0.125 + 0.875 * fraction, 0., 0., 0., 0.1 + 0.9 * fraction}, run.gamma);
            } else {
                Nodes values;
                for (size_t i = 0; i < values.size(); ++i) {
                    double const phase =
                        (x + y + z + 0.5 * (3. + nodes[i % 4] + nodes[i / 4 % 4] + nodes[i / 16])) /
                        n;
                    double const rho = run.problem == "wave" ? density_wave(phase) : 1.;
                    values[i] =
                        conserved({rho, velocity[0], velocity[1], velocity[2], 1.}, run.gamma);
                }
                cells[cell] = analysis(values);
            }
        }
        return cells;
    }

    double timestep(std::vector<Modal> const &cells, Run const &run) {
        double max_speed = 0.;
        for (auto const &modal : cells) {
            auto const values = synthesis(modal);
            for (auto const &u : values) {
                if (!admissible(u, run.gamma)) {
                    throw std::runtime_error("Nonphysical DG state before timestep selection");
                }
                double const c = std::sqrt(run.gamma * pressure(u, run.gamma) / u[0]);
                double const speed =
                    (std::abs(u[1]) + std::abs(u[2]) + std::abs(u[3])) / u[0] + 3. * c;
                max_speed = std::max(max_speed, speed);
            }
        }
        if (!(max_speed > 0. && std::isfinite(max_speed))) {
            throw std::runtime_error("DG4 has no finite positive CFL timestep");
        }
        return run.cfl / (7. * run.cells * max_speed);
    }

    void report(std::vector<Modal> const &cells, Run const &run, double time, size_t steps,
        size_t limited) {
        std::ofstream out;
        if (!run.output.empty()) {
            out.exceptions(std::ios::failbit | std::ios::badbit);
            out.open(run.output);
            out << std::setprecision(17)
                << "x,y,z,density,momentum_x,momentum_y,momentum_z,energy\n";
        }
        State total{};
        double error = 0.;
        double const sinc = std::sin(pi / run.cells) / (pi / run.cells);
        for (size_t i = 0; i < cells.size(); ++i) {
            size_t const n = run.cells;
            double const x = (i % n + 0.5) / n;
            double const y = (i / n % n + 0.5) / n;
            double const z = (i / n / n + 0.5) / n;
            auto const &mean = cells[i][0];
            for (size_t f = 0; f < mean.size(); ++f) {
                total[f] += mean[f];
            }
            if (run.problem == "wave") {
                double const phase = x + y + z - time * (velocity[0] + velocity[1] + velocity[2]);
                double const exact = 1. + (density_wave(phase) - 1.) * sinc * sinc * sinc;
                error += std::abs(mean[0] - exact);
            }
            if (out.is_open()) {
                out << x << ',' << y << ',' << z;
                for (double value : mean) {
                    out << ',' << value;
                }
                out << '\n';
            }
        }
        std::cout << std::setprecision(16) << "dg4 time=" << time << " steps=" << steps
                  << " limited_cell_updates=" << limited << " mass=" << total[0] / cells.size()
                  << " energy=" << total[4] / cells.size();
        if (run.problem == "wave") {
            std::cout << " density_mean_L1=" << error / cells.size();
        }
        std::cout << '\n';
    }

    double number(std::string const &value) {
        size_t used = 0;
        double const result = std::stod(value, &used);
        if (used != value.size() || !std::isfinite(result)) {
            throw std::invalid_argument("Invalid numeric argument: " + value);
        }
        return result;
    }

}    // namespace

int run(int argc, char **argv) {
    try {
        Run options;
        for (int i = 2; i < argc; ++i) {
            std::string const key = argv[i];
            if (key == "--help") {
                std::cout << "unitiger --dg4 [--problem sod|wave|uniform] [--cells N] [--time T] "
                             "[--cfl C] [--gamma G] [--output cell_means.csv]\n";
                return 0;
            }
            if (++i == argc) {
                throw std::invalid_argument("Missing value for " + key);
            }
            std::string const value = argv[i];
            if (key == "--cells") {
                double const n = number(value);
                if (n < 1. || n > std::numeric_limits<int>::max() || n != std::floor(n)) {
                    throw std::invalid_argument("--cells requires a positive integer");
                }
                options.cells = static_cast<int>(n);
            } else if (key == "--time") {
                options.stop = number(value);
            } else if (key == "--cfl") {
                options.cfl = number(value);
            } else if (key == "--gamma") {
                options.gamma = number(value);
            } else if (key == "--problem") {
                options.problem = value;
            } else if (key == "--output") {
                options.output = value;
            } else {
                throw std::invalid_argument("Unknown DG option " + key);
            }
        }
        if (options.stop < 0. || options.cfl <= 0. || options.cfl > 1. || options.gamma <= 1.) {
            throw std::invalid_argument("DG4 expects time >= 0, 0 < cfl <= 1 and gamma > 1");
        }
        if (options.problem != "sod" && options.problem != "wave" && options.problem != "uniform") {
            throw std::invalid_argument("Unknown DG problem " + options.problem);
        }
        auto cells = initialize(options);
        for (auto &cell : cells) {
            double theta;
            if (!limit_positive(cell, options.gamma, theta)) {
                throw std::runtime_error("DG4 initial data has an inadmissible mean");
            }
        }
        double t = 0.;
        size_t steps = 0, limited = 0;
        while (t < options.stop) {
            double dt = std::min(timestep(cells, options), options.stop - t);
            if (!(t + dt > t)) {
                throw std::runtime_error("DG4 timestep fell below time resolution");
            }
            size_t flagged = 0;
            while (!step(cells, options.cells, dt * options.cells, options.gamma,
                options.problem != "sod", flagged)) {
                dt *= 0.5;
                if (!(t + dt > t) ||
                    dt < std::numeric_limits<double>::epsilon() * std::max(1., options.stop)) {
                    throw std::runtime_error(
                        "DG4 cannot obtain an admissible update by reducing the timestep");
                }
            }
            limited += flagged;
            t += dt;
            ++steps;
        }
        report(cells, options, t, steps, limited);
        return 0;
    } catch (std::exception const &error) {
        std::cerr << "unitiger --dg4: " << error.what() << '\n';
        return 1;
    }
}

}    // namespace unitiger_dg4

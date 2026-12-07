// Standalone two-dimensional ideal-gas experiment. From this directory:
// g++ -O3 -DNDEBUG -std=c++17 p1p3_cweno_stability.cpp -o /tmp/p1p3
// python3 p1p3_cweno_matrix.py /tmp/p1p3 p1p3_cweno_results.csv
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using V = std::array<double, 4>;
struct Cell {
    V a, bx, by;
    Cell() {
#ifndef NDEBUG
        for (auto* v : {&a, &bx, &by})
            v->fill(std::numeric_limits<double>::signaling_NaN());
#endif
    }
    Cell(const V& mean, const V& x, const V& y) : a(mean), bx(x), by(y) {}
};
struct Poly { std::array<V, 10> c; };
constexpr double gamma_gas = 1.4;

struct Stats {
    double rho_mean = INFINITY, p_mean = INFINITY;
    double rho_raw = INFINITY, p_raw = INFINITY;
    double rho_used = INFINITY, p_used = INFINITY;
    double max_b = 0;
    long long cells = 0, flagged = 0, scaled = 0;
};

#include "p1p3_cweno_recon.hpp"
#include "p1p3_cweno_rhs.hpp"
#include "p1p3_cweno_cases.hpp"
#include "p1p3_cweno_verify.hpp"

namespace experiment {
using Field = std::vector<Cell>;

double wave_speed(const Field& state, Stats& stats) {
    double max_speed = 0;
    for (const auto& c : state) {
        const auto& a = c.a;
        const double rho = a[0];
        const double vx = a[1] / rho, vy = a[2] / rho;
        const double p = (gamma_gas - 1) * (a[3] - 0.5 * (a[1]*vx + a[2]*vy));
        stats.rho_mean = std::min(stats.rho_mean, rho);
        stats.p_mean = std::min(stats.p_mean, p);
        if (!(rho > 0 && p > 0 && std::isfinite(rho) && std::isfinite(p)))
            throw std::runtime_error("inadmissible cell mean");
        const double sound = std::sqrt(gamma_gas * p / rho);
        max_speed = std::max(max_speed, std::abs(vx) + std::abs(vy) + 2 * sound);
    }
    return max_speed;
}

std::array<long double, 4> totals(const Field& state) {
    std::array<long double, 4> result{};
    for (const auto& c : state)
        for (int v = 0; v < 4; ++v) result[v] += c.a[v];
    return result;
}

void combine(const Field& initial, const Field& base, const Field& deriv,
             double fraction_initial, double dt, Field& output) {
    for (size_t i = 0; i < output.size(); ++i) {
        for (auto mode : {&Cell::a, &Cell::bx, &Cell::by}) {
            for (int v = 0; v < 4; ++v) {
                const double euler = (base[i].*mode)[v] + dt * (deriv[i].*mode)[v];
                (output[i].*mode)[v] = fraction_initial * (initial[i].*mode)[v]
                                          + (1 - fraction_initial) * euler;
            }
        }
    }
}

int run(std::string name, int n, double cfl, double end, std::string mode) {
    const std::string mode_label = mode;
    if (mode.size() > 2 && mode.compare(mode.size()-2, 2, "-L") == 0) {
        use_quadrant_candidates = true;
        mode.resize(mode.size()-2);
    }
    const bool periodic = name != "quad" && name != "sod" && name != "rarefaction";
    const bool nonlinear = mode != "linear";
    const bool project = mode == "full" || mode == "noscale";
    const bool protect = mode == "full" || mode == "noproj";
    if (!(mode == "linear" || mode == "raw" || project || protect))
        throw std::runtime_error("mode must be full, raw, linear, noproj, or noscale");
    if (n < 8 || n % 8 || !(end > 0 && cfl > 0))
        throw std::runtime_error("use positive T and CFL and a grid multiple of 8");
    const double h = 1.0/n;
    Field state(n*n), stage(state.size()), base, deriv;
    initialize(state, n, name);
    const auto initial_sum = totals(state);
    Stats stats;
    int steps = 0, rk = 0;
    double t = 0, dt = 0, drift = 0;
    std::string status = "ok";
    try {
        while (t < end) {
            rk = 0;
            dt = std::min(end - t, cfl * h / wave_speed(state, stats));
            if (!(dt > 0 && std::isfinite(dt)) || t + dt <= t || steps >= 100000)
                throw std::runtime_error("timestep stalled");
            for (rk = 1; rk <= 3; ++rk) {
                const auto& input = rk == 1 ? state : stage;
                rhs(input,n,n,h,periodic,nonlinear,project,protect,base,deriv,stats);
                const double original_weight = rk == 1 ? 0 : (rk == 2 ? 0.75 : 1.0/3);
                combine(state, base, deriv, original_weight, dt, stage);
            }
            state.swap(stage);
            t += dt;
            ++steps;
            rk = 0;
            wave_speed(state, stats);
            if (periodic) {
                const auto sum = totals(state);
                for (int v = 0; v < 4; ++v) {
                    const long double scale = std::max(std::abs(initial_sum[v]),
                                                       static_cast<long double>(state.size()));
                    drift = std::max(drift, static_cast<double>(std::abs(sum[v]-initial_sum[v])/scale));
                }
            }
        }
    } catch (const std::runtime_error& e) {
        status = e.what();
        std::replace(status.begin(), status.end(), ',', '/');
    }
    double error = NAN, bfinal = 0, rho_lo = INFINITY, rho_hi = -INFINITY;
    for (const auto& c : state) {
        bfinal = std::max({bfinal, std::abs(c.bx[0]), std::abs(c.by[0])});
        rho_lo = std::min(rho_lo, c.a[0]);
        rho_hi = std::max(rho_hi, c.a[0]);
    }
    if (status == "ok" && (name == "wave" || name == "vortex")) {
        initialize(stage,n,name,t);
        double total = 0;
        for (size_t i=0; i<state.size(); ++i) total += std::abs(stage[i].a[0]-state[i].a[0]);
        error = total/state.size();
    } else if (status == "ok" && name=="sod") {
        error = sod_l1(state,n,t);
    }
    std::cout << std::setprecision(10) << name << ',' << mode_label << ',' << n << ',' << cfl << ','
        << end << ',' << t << ',' << steps << ',' << rk << ',' << status << ',' << error << ','
        << stats.rho_mean << ',' << stats.p_mean << ',' << stats.rho_raw << ',' << stats.p_raw << ','
        << stats.rho_used << ',' << stats.p_used << ',' << stats.flagged << ',' << stats.scaled << ','
        << stats.cells << ',' << stats.max_b << ',' << bfinal << ',' << rho_lo << ',' << rho_hi << ','
        << (periodic ? drift : NAN) << '\n';
    return status == "ok" ? 0 : 1;
}
} // namespace experiment

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "verify") {
            verify_scheme();
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "header") {
            std::cout << "case,mode,n,cfl,target_t,reached_t,steps,rk_at_failure,status,rho_l1,"
                "min_mean_rho,min_mean_p,min_raw_rho,min_raw_p,min_used_rho,min_used_p,"
                "flagged,scaled,cell_stages,peak_stored_Brho,final_max_Brho,final_min_rho,"
                "final_max_rho,max_conservation_drift\n";
            return 0;
        }
        if (argc != 6) throw std::runtime_error("usage: case N CFL end_time mode | verify | header");
        return experiment::run(argv[1],std::stoi(argv[2]),std::stod(argv[3]),std::stod(argv[4]),argv[5]);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 2;
    }
}

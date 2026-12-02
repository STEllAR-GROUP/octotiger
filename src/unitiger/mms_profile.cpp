// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/unitiger/mms_profile.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#include <fftw3.h>

namespace unitiger_mms {
namespace {
using complex = std::complex<double>;

// The ideal-gas flux has at most eight degree-one factors, and IPR at
// most five. For the campaign WD profile (A=B=1), direct 36^4 sampling
// changes the pressure and internal energy by less than 1.3e-14.
constexpr int side = 18;
constexpr int nodes = side * side * side * side;
constexpr int fields = 15;
constexpr double pi = 3.14159265358979323846;
constexpr complex ik(0.0, 2.0 * pi);

struct release {
    void operator()(void* data) const { fftw_free(data); }
};
using real_buffer = std::unique_ptr<double[], release>;
using complex_buffer = std::unique_ptr<fftw_complex[], release>;
using plan = std::unique_ptr<fftw_plan_s, decltype(&fftw_destroy_plan)>;

real_buffer allocate_real(std::size_t n) {
    real_buffer data(fftw_alloc_real(n));
    if (!data) throw std::bad_alloc();
#ifndef NDEBUG
    std::fill_n(data.get(), n, std::numeric_limits<double>::signaling_NaN());
#endif
    return data;
}

complex_buffer allocate_complex(std::size_t n) {
    complex_buffer data(fftw_alloc_complex(n));
    if (!data) throw std::bad_alloc();
#ifndef NDEBUG
    for (std::size_t i = 0; i < n; ++i)
        data[i][0] = data[i][1] = std::numeric_limits<double>::signaling_NaN();
#endif
    return data;
}

plan checked_plan(fftw_plan p) {
    if (!p) throw std::runtime_error("Cannot create manufactured-solution FFTW plan");
    return plan(p, &fftw_destroy_plan);
}

complex read(const fftw_complex& value) { return {value[0], value[1]}; }

void write(fftw_complex& value, complex z) {
    value[0] = z.real();
    value[1] = z.imag();
}

int wave(int i) { return i <= side / 2 ? i : i - side; }
int wrap(int k, int n) { return (k % n + n) % n; }

std::array<int, 4> wavevector(int index) {
    std::array<int, 4> k;
    for (int d = 3; d >= 0; --d) {
        k[d] = wave(index % side);
        index /= side;
    }
    return k; // t,x,y,z
}

// Produce a real, zero-mean field bounded in absolute value by one. Drawing
// both members of each pair together enforces Hermitian symmetry exactly.
void random_profile(fftw_complex* work, fftw_plan backward, std::mt19937_64& rng,
        double mean, double amplitude, double* values) {
    const auto uniform = [&rng]() { return double(rng() >> 11) * 0x1p-52 - 1.0; };
    double norm = 0.0;
    for (int i = 0; i < nodes; ++i) {
        const auto k = wavevector(i);
        int conjugate = 0, radius2 = 0;
        for (int kd : k) {
            conjugate = side * conjugate + wrap(-kd, side);
            radius2 += kd * kd;
        }
        if (i > conjugate) continue;
        const double real = uniform();
        const double imag = uniform();
        const complex draw(real, imag);
        const double filter = radius2 > 0 && radius2 < 3 ?
            0.5 * (1.0 + std::cos(pi * std::sqrt(radius2 / 3.0))) : 0.0;
        const auto value = filter * draw;
        write(work[i], value);
        write(work[conjugate], std::conj(value));
        norm += 2.0 * std::abs(value);
    }
    fftw_execute(backward);
    const double scale = amplitude / norm;
    for (int i = 0; i < nodes; ++i) values[i] = mean + scale * work[i][0];
}

struct component {
    int bin;
    int time_bin;
    complex value;
};

struct box_filter {
    int bin;
    complex average;
    std::array<complex, 3> torque_moment;
};

box_filter make_filter(int n, const std::array<int, 4>& k) {
    const int ix = wrap(k[1], n), iy = wrap(k[2], n), iz = wrap(k[3], n);
    box_filter box;
    // FFTW's complex-to-real input retains only the nonnegative z half.
    box.bin = iz <= n / 2 ? (ix * n + iy) * (n / 2 + 1) + iz : -1;
    // The FFT origin is the left domain boundary: physical x maps to x+1/2.
    // The phase moves the inverse FFT nodes half a cell to cell centers.
    const complex center = std::polar(1.0 / nodes, pi * (k[1] + k[2] + k[3]) / n);
    std::array<double, 3> sinc, dsinc;
    for (int d = 0; d < 3; ++d) {
        const double z = pi * k[d+1] / n;
        sinc[d] = z == 0 ? 1.0 : std::sin(z) / z;
        dsinc[d] = z == 0 ? 0.0 : (std::cos(z) - sinc[d]) / z;
    }
    box.average = center * (sinc[0] * sinc[1] * sinc[2]);
    for (int d = 0; d < 3; ++d) {
        const int a = (d+1)%3, b = (d+2)%3;
        // <(x-x_center) cross grad p> for a single Fourier mode of p.
        box.torque_moment[d] = center * (pi / n * sinc[d]) *
            (k[b+1] * dsinc[a] * sinc[b] - k[a+1] * dsinc[b] * sinc[a]);
    }
    return box;
}

void append(std::vector<component>& modes, int bin, int kt, complex value) {
    // Remove only numerical noise from the forward transform.
    if (std::abs(value) > std::numeric_limits<double>::epsilon())
        modes.push_back({bin, wrap(kt, side), value});
}
} // namespace

struct profile::implementation {
    implementation(int n, unitiger_riemann::solver selected,unitiger_riemann::energy_flux energy,
        const eos_parameters& eos);
    void evaluate(int quantity, double time, double* result);
    void add_torque(int d, double time, double* result);

    int n;
    int bins;
    double tau_scale = 1.0;
    complex_buffer slice;
    plan inverse{nullptr, &fftw_destroy_plan};
    // U, d_t U + div F, and the three cell-averaged pressure gradients.
    std::array<std::vector<component>, 2 * fields + 3> modes;
    std::array<complex, side> phase;
    double phase_time = std::numeric_limits<double>::quiet_NaN();
    std::array<real_buffer, 3> dp;
    double gradient_time = std::numeric_limits<double>::quiet_NaN();
};

profile::implementation::implementation(int grid_size, unitiger_riemann::solver selected,unitiger_riemann::energy_flux energy_form,
        const eos_parameters& eos)
    : n(grid_size), bins(n * n * (n/2 + 1)), slice(allocate_complex(bins)) {
    auto output = allocate_real(n * n * n);
    inverse = checked_plan(fftw_plan_dft_c2r_3d(n, n, n, slice.get(), output.get(),
        FFTW_ESTIMATE | FFTW_UNALIGNED));
    output.reset();

    auto work = allocate_complex(nodes);
    const int dimensions[] = {side, side, side, side};
    auto forward = checked_plan(fftw_plan_dft(4, dimensions, work.get(), work.get(), FFTW_FORWARD, FFTW_ESTIMATE));
    auto backward = checked_plan(fftw_plan_dft(4, dimensions, work.get(), work.get(), FFTW_BACKWARD, FFTW_ESTIMATE));
    std::array<real_buffer, fields> u;
    for (auto& field : u) field = allocate_real(nodes);
    std::array<real_buffer, 3> velocity;
    for (auto& v : velocity) v = allocate_real(nodes);
    auto pressure = allocate_real(nodes);
    std::mt19937_64 rng(519);
    auto generate = [&](double mean, double amplitude, double* result) {
        random_profile(work.get(), backward.get(), rng, mean, amplitude, result);
    };
    generate(1.0, 0.10, u[0].get());
    generate(1.0, 0.035, u[2].get()); // q, replaced with tau below
    generate(0.1, 0.05, u[3].get());
    constexpr double bulk_velocity[] = {0.20, -0.15, 0.10};
    for (int d = 0; d < 3; ++d) {
        generate(bulk_velocity[d], 0.12, velocity[d].get());
        generate(0.02, 0.03, u[7+d].get());
    }
    for (int s = 0; s < 4; ++s) generate(0.2, 0.016, u[10+s].get());

    // T0 normalizes the reference internal energy density to one. Keep
    // tau/T0 in the FFT to remove roundoff modes at the same relative scale
    // as the other fields. Restore physical temperature on evaluation.
    constexpr double gamma_minus_one = 7.0/5.0 - 1.0;
    if (eos.kind == material::ipr) {
        const double gas = eos.gas_constant *
            std::accumulate(eos.inverse_mu.begin(),eos.inverse_mu.end(),0.0) /
            (eos.inverse_mu.size() * gamma_minus_one);
        const double rad = eos.radiation_constant;
        if (!(gas > 0 && rad > 0))
            throw std::invalid_argument("IPR manufactured solution requires positive EOS coefficients");
        double low=0.0, high=std::min(1.0/gas,std::pow(1.0/rad,0.25));
        for (int j=0; j<55; ++j) {
            const double mid=(low+high)*0.5;
            if (gas*mid+rad*std::pow(mid,4)>1.0) high=mid;
            else low=mid;
        }
        tau_scale=(low+high)*0.5;
    }
    if (eos.kind == material::wd && !(eos.cold_a > 0 && eos.cold_b > 0))
        throw std::invalid_argument("WD manufactured solution requires positive EOS coefficients");

    for (int i = 0; i < nodes; ++i) {
        const double rho = u[0][i], q = u[2][i];
        double remaining = rho;
        for (int s = 0; s < 4; ++s) {
            u[10+s][i] *= rho;
            remaining -= u[10+s][i];
        }
        u[14][i] = remaining;
        double energy;
        if (eos.kind == material::ipr) {
            const double t = tau_scale*q;
            double particles = 0.0;
            for (int s=0; s<5; ++s) particles += u[10+s][i]*eos.inverse_mu[s];
            const double pgas = eos.gas_constant*particles*t;
            const double t2 = t*t, erad = eos.radiation_constant*t2*t2;
            energy = pgas/gamma_minus_one + erad;
            pressure[i] = pgas + erad/3.0;
        } else {
            const double q2 = q*q, q5 = q*q2*q2;
            energy = q5*q2;
            u[2][i] = q5;
            pressure[i] = gamma_minus_one*energy;
            if (eos.kind == material::wd) {
                // Independent analytic cold EOS for the reference. The
                // small-x expansion avoids cancellation in the pressure.
                const double x=std::cbrt(rho/eos.cold_b), xx=x*x;
                const double root=std::sqrt(1.0+xx);
                const double pc=eos.cold_a*(x<0.05 ?
                    x*xx*xx*(1.6+xx*(-4.0/7.0+xx*(1.0/3.0-xx*5.0/22.0))) :
                    (x*(2.0*xx-3.0)*root+3.0*std::asinh(x)));
                pressure[i] += pc;
                energy += 8.0*eos.cold_a*x*x*x*xx/(1.0+root)-pc;
            }
        }
        for (int d = 0; d < 3; ++d) {
            u[4+d][i] = rho * velocity[d][i];
            energy += 0.5 * u[4+d][i] * velocity[d][i];
        }
        u[1][i] = energy;
    }

    std::vector<box_filter> boxes;
    boxes.reserve(side * side * side);
    for (int j = 0; j < side * side * side; ++j)
        boxes.push_back(make_filter(n, wavevector(j)));
    auto p_hat = allocate_complex(nodes);
    for (int i = 0; i < nodes; ++i) write(work[i], pressure[i]);
    fftw_execute(forward.get());
    for (int i = 0; i < nodes; ++i) {
        const auto k = wavevector(i);
        write(p_hat[i], read(work[i]));
        const auto& box = boxes[i % boxes.size()];
        if (box.bin < 0) continue;
        for (int d = 0; d < 3; ++d)
            append(modes[2*fields+d], box.bin, k[0], ik * double(k[d+1]) * read(work[i]) * box.average);
    }

    auto derivative = allocate_complex(nodes);
    for (int f = 0; f < fields; ++f) {
        for (int i = 0; i < nodes; ++i) write(work[i], u[f][i]);
        fftw_execute(forward.get());
        for (int i = 0; i < nodes; ++i) {
            const auto kt = wave(i / (side * side * side));
            const auto& box = boxes[i % boxes.size()];
            const auto u_hat = read(work[i]);
            write(derivative[i], ik * double(kt) * u_hat);
            if (box.bin >= 0) append(modes[f], box.bin, kt, box.average * u_hat);
        }
        for (int d = 0; d < 3; ++d) {
            for (int i = 0; i < nodes; ++i) {
                double flux = u[f][i] * velocity[d][i];
                if (f == 1) flux += pressure[i] * velocity[d][i];
                // pot stores rho*phi. The HLLC energy equation also transports
                // this potential energy across the face with the mass flux.
                if (f == 1 && energy_form == unitiger_riemann::energy_flux::gas_plus_potential && selected != unitiger_riemann::solver::legacy)
                    flux += u[3][i] * velocity[d][i];
                if (f == 4+d) flux += pressure[i];
                write(work[i], flux);
            }
            fftw_execute(forward.get());
            for (int i = 0; i < nodes; ++i) {
                const auto k = wavevector(i);
                write(derivative[i], read(derivative[i]) + ik * double(k[d+1]) * read(work[i]));
            }
        }
        for (int i = 0; i < nodes; ++i) {
            const auto& box = boxes[i % boxes.size()];
            if (box.bin < 0) continue;
            complex value = read(derivative[i]) * box.average;
            if (f >= 7 && f < 10) value += read(p_hat[i]) * box.torque_moment[f-7];
            append(modes[fields+f], box.bin, wave(i / (side * side * side)), value);
        }
    }
}

void profile::implementation::evaluate(int quantity, double time, double* result) {
    if (time != phase_time) {
        for (int j = 0; j < side; ++j) phase[j] = std::polar(1.0, 2*pi*wave(j)*time);
        phase_time = time;
    }
    for (int j = 0; j < bins; ++j) slice[j][0] = slice[j][1] = 0.0;
    for (const auto& mode : modes[quantity]) {
        const complex v = mode.value * phase[mode.time_bin];
        slice[mode.bin][0] += v.real();
        slice[mode.bin][1] += v.imag();
    }
    fftw_execute_dft_c2r(inverse.get(), slice.get(), result);
    if (tau_scale != 1.0 && (quantity==2 || quantity==fields+2)) {
        for (int i=0; i<n*n*n; ++i) result[i] *= tau_scale;
    }
}

void profile::implementation::add_torque(int d, double time, double* result) {
    if (time != gradient_time) {
        for (int j = 0; j < 3; ++j) {
            if (!dp[j]) dp[j] = allocate_real(n*n*n);
            evaluate(2*fields+j, time, dp[j].get());
        }
        gradient_time = time;
    }
    const int a = (d+1)%3, b = (d+2)%3;
    const double dx = 1.0 / n;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            for (int k = 0; k < n; ++k) {
                const int index = (i*n+j)*n+k;
                const int cell[] = {i,j,k};
                result[index] += ((cell[a]+0.5)*dx-0.5) * dp[b][index]
                               - ((cell[b]+0.5)*dx-0.5) * dp[a][index];
            }
        }
    }
}

profile::profile(int n, unitiger_riemann::solver selected,unitiger_riemann::energy_flux energy)
    : profile(n,selected,energy,{}) {}

profile::profile(int n, unitiger_riemann::solver selected,unitiger_riemann::energy_flux energy,
        eos_parameters eos)
    : impl_(std::make_unique<implementation>(n,selected,energy,eos)) {}
profile::~profile() = default;

void profile::state(double time, int field, double* values) {
    impl_->evaluate(field, time, values);
}

void profile::source(double time, int field, double* values) {
    impl_->evaluate(fields+field, time, values);
    if (field >= 7 && field < 10) impl_->add_torque(field-7, time, values);
}
} // namespace unitiger_mms

// Compare the production Hanawa-Mullen block operators. Build the explicit
// multigrid_gravity_hanawa_bench target in a Release build and pin the process
// to one physical core. Run the CUDA benchmark with exclusive use of its GPU.
#include "src/multigrid_gravity/multigrid/hanawa_kernel.hpp"
#include "src/multigrid_gravity/real.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace mg = octotiger::multigrid::detail;
using Clock = std::chrono::steady_clock;
constexpr int n = OCTOTIGER_GRIDDIM, wide = n + 4, narrow = n + 2;
constexpr int cells = n * n * n, face_count = (n + 1) * n * n;
constexpr int native_variants = 4;

struct Fields
{
    std::unique_ptr<double[]> phi, fx, fy, fz;
};

// Each leaf owns its fields, like the solver. All variants overwrite the
// same output buffers and see the same block ordering and allocation layout.
struct Fixture
{
    bool faces;
    std::vector<Fields> storage;
    std::vector<mg::HanawaBlock> blocks;

    Fixture(int count, bool faces)
      : faces(faces) {
        storage.reserve(count);
        blocks.reserve(count);
        for (int b = 0; b < count; ++b) {
            auto& f = storage.emplace_back();
            f.phi.reset(mg::allocate_numeric<double>(wide * wide * wide));
            if (faces) {
                f.fx.reset(mg::allocate_numeric<double>(narrow * narrow * narrow));
                f.fy.reset(mg::allocate_numeric<double>(face_count));
            }
            f.fz.reset(mg::allocate_numeric<double>(faces ? face_count : cells));
            blocks.push_back(
                {f.phi.get(), f.fx.get(), f.fy.get(), f.fz.get(), 1. + 0.125 * (b % 8)});
        }
    }

    void fill(double offset) {
        std::mt19937 generator(7103);
        for (auto& f : storage) {
            for (int k = -2; k < n + 2; ++k)
                for (int j = -2; j < n + 2; ++j)
                    for (int i = -2; i < n + 2; ++i) {
                        const int outside =
                            (i < 0 || i >= n) + (j < 0 || j >= n) + (k < 0 || k >= n);
                        const double value = outside > 1 ?
                            std::numeric_limits<double>::quiet_NaN() :
                            offset + std::generate_canonical<double, 53>(generator) - 2.;
                        f.phi[i + 2 + wide * (j + 2 + wide * (k + 2))] = value;
                    }
        }
    }

    void poison_outputs() {
        const auto poison = std::numeric_limits<double>::quiet_NaN();
        for (auto& f : storage) {
            if (faces) {
                std::fill_n(f.fx.get(), narrow * narrow * narrow, poison);
                std::fill_n(f.fy.get(), face_count, poison);
            }
            std::fill_n(f.fz.get(), faces ? face_count : cells, poison);
        }
    }

    double verify(int variant) const {
        // Evaluate in long double with the local constant removed before
        // multiplication. The error allowance scales with stencil differences,
        // so a large potential offset cannot hide lost significant digits.
        double worst = 0.;
        for (const auto& b : blocks) {
            for (int axis = 0; axis < (faces ? 3 : 1); ++axis) {
                const int nx = n + (faces && axis == 0), ny = n + (faces && axis == 1);
                const int nz = n + (faces && axis == 2);
                for (int k = 0; k < nz; ++k)
                    for (int j = 0; j < ny; ++j)
                        for (int i = 0; i < nx; ++i) {
                            const auto* p = b.phi + i + 2 + wide * (j + 2 + wide * (k + 2));
                            long double sum = 0., magnitude = 0.;
                            auto term = [&](int delta, int weight) {
                                const auto x = weight * (static_cast<long double>(p[delta]) - p[0]);
                                sum += x;
                                magnitude += std::abs(x);
                            };
                            long double scale = static_cast<long double>(b.inverse_h) / 12;
                            double actual;
                            if (faces) {
                                const int stride = axis == 0 ? 1 : axis == 1 ? wide : wide * wide;
                                term(-2 * stride, -1);
                                term(-stride, 15);
                                term(stride, 1);
                                if (axis == 0)
                                    actual = b.fx[i + 1 + narrow * (j + 1 + narrow * (k + 1))];
                                else
                                    actual = (axis == 1 ? b.fy : b.fz)[i + n * (j + ny * k)];
                            } else {
                                for (const int stride : {1, wide, wide * wide}) {
                                    term(-2 * stride, -1);
                                    term(-stride, 16);
                                    term(stride, 16);
                                    term(2 * stride, -1);
                                }
                                scale *= b.inverse_h;
                                actual = b.fz[i + n * (j + n * k)];
                            }
                            const double error = double(std::abs(actual - scale * sum));
                            const double tolerance = 32 * std::numeric_limits<double>::epsilon() *
                                double(std::max(1.L, scale * magnitude));
                            if (!(error <= tolerance)) {
                                std::ostringstream message;
                                message << "variant " << variant
                                        << (faces ? " face " : " Laplacian ") << axis
                                        << " mismatch at (" << i << ',' << j << ',' << k
                                        << "), error " << error << ", tolerance " << tolerance;
                                throw std::runtime_error(message.str());
                            }
                            worst = std::max(worst, error);
                        }
            }
        }
        return worst;
    }
};

double quantile(const std::vector<double>& sorted, double fraction) {
    const double index = (sorted.size() - 1) * fraction;
    const auto low = static_cast<std::size_t>(index),
               high = static_cast<std::size_t>(std::ceil(index));
    return sorted[low] + (index - low) * (sorted[high] - sorted[low]);
}

// measure(v, r) returns seconds per complete pass through the given blocks.
// Rotate the order so clock, cache, and thermal drift are shared across variants.
template <std::size_t Count, class Measure>
void report(const char* backend, const Fixture& data, int samples, int target_ms,
    const std::array<double, Count>& errors, Measure measure) {
    constexpr int variants = int(Count);
    int repeats = 1;
    double per_pass;
    do {
        per_pass = measure(0, repeats);
        if (per_pass * repeats >= 0.001)
            break;
        repeats *= 4;
    } while (repeats < (1 << 20));
    const auto requested = std::ceil(target_ms * 0.001 / per_pass);
    if (!(requested > 0. && requested <= std::numeric_limits<int>::max()))
        throw std::runtime_error("target duration exceeds the timer's repeat-count range");
    repeats = int(requested);
    // One full unmeasured round lets clocks settle after the reference checks
    // and warms each implementation's code and buffers at the timed batch size.
    for (int v = 0; v < variants; ++v)
        measure(v, repeats);
    std::array<std::vector<double>, variants> times;
    for (int s = 0; s < samples; ++s)
        for (int i = 0; i < variants; ++i) {
            const int v = (s + i) % variants;
            times[v].push_back(1.e6 * measure(v, repeats));
        }
    for (auto& time : times)
        std::sort(time.begin(), time.end());
    for (int v = 0; v < variants; ++v) {
        const auto median = quantile(times[v], 0.5);
        std::cout << backend << ',' << (data.faces ? "faces" : "laplacian") << ',' << v << ',' << n
                  << ',' << data.blocks.size() << ',' << samples << ',' << repeats << ',' << median
                  << ',' << quantile(times[v], 0.25) << ',' << quantile(times[v], 0.75) << ','
                  << quantile(times[0], 0.5) / median << ',' << errors[v] << '\n';
    }
}

template <int variants, class Apply>
std::array<double, variants> check_and_time(
    const char* backend, Fixture& data, int samples, int target_ms, Apply apply) {
    std::array<double, variants> errors{};
    for (const double offset : {1.e12, 0.}) {
        data.fill(offset);
        for (int v = 0; v < variants; ++v) {
            data.poison_outputs();
            apply(v);
            errors[v] = std::max(errors[v], data.verify(v));
        }
    }
    if (samples == 0)
        return errors;
    report(backend, data, samples, target_ms, errors, [&](int v, int repeats) {
        const auto begin = Clock::now();
        for (int i = 0; i < repeats; ++i)
            apply(v);
        return std::chrono::duration<double>(Clock::now() - begin).count() / repeats;
    });
    return errors;
}

void run(const std::string& backend, bool faces, int count, int samples, int target_ms) {
    Fixture data(count, faces);
#ifdef OCTOTIGER_MG_KOKKOS_SIMD
    if (backend == "kokkos") {
        check_and_time<2>("kokkos", data, samples, target_ms, [&](int v) {
            if (v == 0)
                mg::hanawa_cpu(data.blocks.data(), data.blocks.size(), faces);
            else
                mg::hanawa_kokkos(data.blocks.data(), data.blocks.size(), faces);
        });
        return;
    }
#endif
#ifdef OCTOTIGER_MG_CUDA
    if (backend == "cuda") {
        std::array<std::unique_ptr<mg::HanawaCuda>, native_variants> gpu;
        for (int v = 0; v < native_variants; ++v)
            gpu[v] = std::make_unique<mg::HanawaCuda>(data.blocks.size(), faces, 0, v);
        const auto errors = check_and_time<native_variants>("cuda_full", data, samples, target_ms,
            [&](int v) { gpu[v]->apply(data.blocks.data(), data.blocks.size()); });
        if (samples)
            report("cuda_device", data, samples, target_ms, errors, [&](int v, int repeats) {
                return gpu[v]->benchmark_device(data.blocks.data(), data.blocks.size(), repeats);
            });
        return;
    }
#endif
    check_and_time<native_variants>(backend.c_str(), data, samples, target_ms, [&](int v) {
        for (const auto& b : data.blocks)
            mg::hanawa_cpu_variant(b, faces, v);
    });
}

int positive(const char* text) {
    std::size_t parsed;
    const int result = std::stoi(text, &parsed);
    if (result < 1 || parsed != std::string(text).size())
        throw std::invalid_argument("expected a positive integer");
    return result;
}
}    // namespace

int main(int argc, char** argv) {
    try {
        const std::string backend = argc >= 2 ? argv[1] : "";
        if (argc > 5 || (backend != "cuda" && backend != "cpu" && backend != "kokkos"))
            throw std::invalid_argument(
                "usage: multigrid_gravity_hanawa_bench cpu|cuda|kokkos [blocks "
                "[samples|check [target_ms]]]");
#ifndef OCTOTIGER_MG_CUDA
        if (backend == "cuda")
            throw std::invalid_argument("CUDA benchmark requires OCTOTIGER_WITH_CUDA=ON");
#endif
        if (backend == "kokkos") {
#ifdef OCTOTIGER_MG_KOKKOS_SIMD
            std::cerr << "Kokkos SIMD lanes=" << mg::hanawa_kokkos_lanes()
                      << ", variant 0=native CPU, variant 1=Kokkos SIMD\n";
#else
            throw std::invalid_argument("Kokkos benchmark requires the Kokkos SIMD CPU build");
#endif
        }
        const int blocks = argc > 2 ? positive(argv[2]) : 64;
        const int samples =
            argc > 3 ? (std::string(argv[3]) == "check" ? 0 : positive(argv[3])) : 12;
        const int target_ms = argc > 4 ? positive(argv[4]) : 20;
        if (samples)
            std::cout << std::setprecision(9)
                      << "backend,operator,variant,width,blocks,samples,repeats,median_us,p25_us,"
                         "p75_us,speedup,max_abs_error\n";
        run(backend, false, blocks, samples, target_ms);
        run(backend, true, blocks, samples, target_ms);
        if (!samples)
            std::cout << (backend == "kokkos" ? "Both" : "All four")
                      << " Laplacian and face variants passed both offset checks.\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

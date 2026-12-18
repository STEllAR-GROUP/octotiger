// Copyright (c) 2026 AUTHORS. Distributed under the Boost Software License, Version 1.0.
#include <array>
#include <cmath>
#include <cstdio>
#include <vector>

#include "octotiger/defs.hpp"
#include "octotiger/unitiger/safe_real.hpp"
#include "octotiger/unitiger/hydro_impl/reconstruct_kernel_templates.hpp"

namespace {
constexpr double pi = 3.1415926535897932384626433832795;
constexpr int fields = spc_i + 2;
constexpr std::array<int, 2> z_faces{4, 22};

double cell_average(int j, int n, bool step) {
    if (step) {
        int const periodic = (j % n + n) % n;
        return periodic < n / 2 ? 0.2 : 0.8;
    }
    double const x = (j + 0.5) / n;
    double const h = pi / n;
    return 0.45 + 0.30 * std::cos(2.0 * pi * x) * std::sin(h) / h;
}

template<typename Simd, typename Mask>
void measure(char const *backend, int n, bool swap, bool step) {
    static_assert(spc_i == lx_i + 3);
    static_assert(INX % Simd::size() == 0);
    std::vector<double> input(fields * u_face_offset);
    std::vector<double> output(fields * q_face_offset);
    std::vector<double> coords(3 * q_inx3);
    std::vector<double> angular(3 * am_offset);
    std::array<int, fields> flags{};
    for (int block = 0; block < n; block += INX) {
        for (int x = 0; x < inx_large; ++x) {
            for (int y = 0; y < inx_large; ++y) {
                for (int z = 0; z < inx_large; ++z) {
                    int const index = (x * inx_large + y) * inx_large + z;
                    double const first = cell_average(block + z - 3, n, step);
                    input[rho_i * u_face_offset + index] = 1.0;
                    input[egas_i * u_face_offset + index] = 1.5;
                    input[tau_i * u_face_offset + index] = std::pow(1.5, 0.6);
                    input[spc_i * u_face_offset + index] = swap ? 1.0 - first : first;
                    input[(spc_i + 1) * u_face_offset + index] = swap ? first : 1.0 - first;
                }
            }
        }
        for (int z = 0; z < INX; z += Simd::size()) {
            int const index = (3 * inx_large + 3) * inx_large + (3 + z);
            int const q = (q_inx + 1) * q_inx + (1 + z);
            cell_reconstruct_inner_loop_p1_simd<Simd, Mask>(fields, -1, flags.data(),
                flags.data(), output.data(), input.data(), angular.data(), 1.0 / n,
                nullptr, index, q, NDIR, 3);
            for (int const face : z_faces) {
                for (int phase = 0; phase < 2; ++phase) {
                    if (phase == 1) {
                        cell_reconstruct_inner_loop_p2_simd<Simd, Mask>(0.0, -1,
                            output.data(), coords.data(), input.data(), angular.data(),
                            1.0 / n, face, index, q, NDIR, 3, 2, fields);
                    }
                    for (size_t lane = 0; lane < Simd::size(); ++lane) {
                        int const j = block + z + static_cast<int>(lane);
                        int const k = q + lane + face * q_dir_offset;
                        double const s0 = output[spc_i * q_face_offset + k];
                        double const s1 = output[(spc_i + 1) * q_face_offset + k];
                        std::printf("%s,%d,%d,%d,%d,%d,%d,%.17g,%.17g\n",
                            backend, n, step, swap, phase, j, xloc[face][2], s0, s1);
                    }
                }
            }
        }
    }
}
}

int main() {
    std::puts("backend,N,step,swapped,normalized,cell,side,species_1,species_2");
    for (int const n : {32, 64, 128, 256}) {
        for (bool const swap : {false, true}) {
            for (bool const step : {false, true}) {
                measure<host_simd_t, host_simd_mask_t>("host_simd", n, swap, step);
                measure<device_simd_t, device_simd_mask_t>("scalar_simd", n, swap, step);
            }
        }
    }
}

// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace bench {
constexpr int n = 8, bw = 3, nf = 15, pitch = n + 2*bw, cells = pitch*pitch*pitch;
constexpr int interior = n*n*n, faces = (n+1)*n*n;
constexpr int flux_values = 3*nf*faces, record = 5+2*nf, result_size = flux_values + record;

// Standalone ABI mirroring physics<3>. Definitions live in a separate translation
// unit so a kernel cannot specialize its EOS/dual-energy branches at compile time.
struct physics {
    static constexpr int rho_i=0, egas_i=1, tau_i=2, pot_i=3, sx_i=4, lx_i=7, spc_i=10;
    static double fgamma_, de_switch_1, A_, B_, IPR_IC_, IPR_RC_, IPR_NR_tol, IPR_eint_floor;
    static int IPR_NR_maxiter;
    static double mu_[5];
};
struct step {
    double a=0., x, y, z;
    int dim;
    std::vector<double> ul, ur;
};
using fields = std::vector<std::vector<double>>;
struct block {
    fields u, x;
    double omega;
};
template<class T>
std::unique_ptr<T[]> storage(std::size_t count) {
    std::unique_ptr<T[]> ptr(new T[count]);
#ifndef NDEBUG
    std::fill_n(ptr.get(), count, std::numeric_limits<T>::has_signaling_NaN ?
        std::numeric_limits<T>::signaling_NaN() : T(-1));
#endif
    return ptr;
}
struct settings {
    std::string backend="cpu";
    int batch=8, samples=12, repeats=3, warmup=2, variant=-1;
    bool verify_only=false, time_only=false;
};
struct output {
    explicit output(std::size_t blocks) : data(storage<double>(blocks*result_size)) {}
    double* at(std::size_t b) { return data.get()+b*result_size; }
    const double* at(std::size_t b) const { return data.get()+b*result_size; }
    std::unique_ptr<double[]> data;
};
std::vector<block> inputs(int batch);
void compare(const char* backend, int variant, int batch, const output& expected, const output& actual);
using runner = std::function<double(int variant, int repeats)>;
void measure(const settings&, const char* path, const runner&);
void host_reference(const std::vector<block>& inputs, output& result);
void cpu(const settings&, const std::vector<block>&);
#ifdef PPM4_BENCH_CUDA
void cuda(const settings&, const std::vector<block>&);
#endif
} // namespace bench

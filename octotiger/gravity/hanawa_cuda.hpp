#pragma once
#include <cuda_runtime_api.h>

namespace octotiger::hanawa::cuda {
constexpr int n=OCTOTIGER_GRIDDIM, cells=n*n*n;
constexpr int phi_size=(n+6)*(n+6)*(n+6), rho_size=(n+2)*(n+2)*(n+2);
constexpr int mass_size=(n+3)*(n+3)*(n+3);
constexpr int metadata=phi_size+rho_size+3*mass_size;
constexpr int input_size=metadata+4, output_size=4*cells;
cudaError_t launch(const double* input, double* output, int count, cudaStream_t stream);
}

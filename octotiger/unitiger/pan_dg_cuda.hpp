// Distributed under the Boost Software License, Version 1.0.
#pragma once

namespace octotiger::pan_dg {
// Host layout is [field][mode][cell], with z contiguous. The returned time
// covers the resident SSPRK stages, including the final device synchronization.
double advance_cuda(double* host_state, int n, double dx, double gamma, double dt,
    int steps, bool analytic_boundary = false, bool oe = false);
}

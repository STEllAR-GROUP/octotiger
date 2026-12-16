// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.
#pragma once

// Keep the CUDA translation unit independent of HPX and its host ABI.
namespace octotiger { namespace radiation {

// Borrowed host arrays with RAD_N3 entries and the standard rindex layout.
// Only interior face indices of the output are written. For variable
// extinction only the interior and one adjacent face layer of tau are valid.
struct transport_block {
    const double* u[4];
    const double* x[2]; // Interior x and y coordinates, INX entries per axis.
    const double* tau;
    double* flux[3][4];
    double omega, c, uniform_tau;
};

void scalar_transport(const transport_block&);
void simd_transport(const transport_block& b);
#ifdef OCTOTIGER_HAVE_RADIATION_CUDA
void cuda_transport(const transport_block& b);
#endif

}}

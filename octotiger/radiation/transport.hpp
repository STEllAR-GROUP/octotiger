// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.
#pragma once

// Keep the CUDA translation unit independent of HPX and its host ABI.
namespace octotiger { namespace radiation {

// Compact fluxes in z-fastest order. Face indices are relative to the
// interior. Only the face-normal coordinate can reach n.
constexpr int face_index(int n, int d, int i, int j, int k) {
    return (i * (n + (d == 1)) + j) * (n + (d == 2)) + k;
}

// Input moments and depths use the padded rindex layout. For variable
// extinction only the interior and one adjacent face layer of tau are valid.
struct transport_block {
    const double* u[4];
    const double* x[2]; // Interior x and y coordinates, INX entries per axis.
    const double* tau;
    double* flux[3][4];
    double omega, c, uniform_tau;
    double packet_speed = 0.; // dx / (3 dt), zero for flux-only diagnostics
};

void scalar_transport(const transport_block&);
void simd_transport(const transport_block& b);
#ifdef OCTOTIGER_HAVE_RADIATION_CUDA
void cuda_transport(const transport_block& b);
constexpr int cuda_transport_limit = 8;
// Each batch has a common depth layout, with independent block geometry.
// A driver owns its slot exclusively until the download is complete.
// Direct, unqueued callers use their thread-local buffer instead.
void cuda_transport_batch(const transport_block* const* blocks, int count, int driver = -1);
#endif

}}

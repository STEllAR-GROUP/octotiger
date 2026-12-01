// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/cweno_face4.hpp"
#include "octotiger/unitiger/unitiger.hpp"
#include "octotiger/unitiger/hydro.hpp"
#include "octotiger/unitiger/physics.hpp"
#include "octotiger/unitiger/physics_impl.hpp"
#include "octotiger/unitiger/cweno4.hpp"

#if __has_include(<experimental/simd>)
#include "cweno3_batch.hpp"
#include "cweno4_batch.hpp"
#endif

namespace unitiger_reconstruction {

simd_options resolve_simd(scheme reconstruction, int width, hllc_layout layout) {
    if (reconstruction != scheme::weno3 && reconstruction != scheme::weno4)
        return {1, hllc_layout::face4};
#if __has_include(<experimental/simd>)
    constexpr int native_width = std::experimental::native_simd<double>::size();
#else
    constexpr int native_width = 1;
#endif
    // The largest scheduled group consists of two four-point faces.
    constexpr int donors = std::min(native_width, 8);
    static_assert(donors == 1 || donors == 2 || donors == 4 || donors == 8);
    constexpr auto packing = native_width >= 8 ? hllc_layout::faces : hllc_layout::face4;
    return {width == 0 ? donors : width, layout == hllc_layout::automatic ? packing : layout};
}

void reconstruct_face4(scheme reconstruction, const hydro::state_type& u,
        int cell, const std::array<int,3>& strides, double dx, double* traces) {
    const int nf = static_cast<int>(u.size());
    const auto store = [=](int axis, int side, int q, int f, double value) {
        traces[4*((2*axis+side)*nf+f)+q] = value;
    };
    if (reconstruction == scheme::weno4)
        unitiger_weno::reconstruct_cell4<3,physics<3>>(u, cell, strides, dx, store);
    else
        unitiger_weno::reconstruct_cell<3,physics<3>>(u, cell, strides, dx, store);
}

namespace {

template<int Width>
void reconstruct_cells(scheme reconstruction, const hydro::state_type& u,
        int first, const std::array<int,3>& strides, double dx, double* traces) {
    const int nf = static_cast<int>(u.size());
#if __has_include(<experimental/simd>)
    unitiger_weno::detail::batch_context<Width> context(nf, traces);
    if (context.prepare(u, first)) {
        if (reconstruction == scheme::weno4)
            unitiger_weno::detail::compute_cweno4_batch(u, first, strides, dx, context);
        else
            unitiger_weno::detail::compute_cweno3_batch(u, first, strides, dx, context);
        return;
    }
#endif
    if constexpr (Width == 8) {
        // One half can still use SIMD if only the other half needs dual energy.
        for (int offset : {0,4})
            reconstruct_cells<4>(reconstruction, u, first+offset, strides, dx, traces+offset*24*nf);
    } else {
        for (int lane = 0; lane < Width; ++lane)
            reconstruct_face4(reconstruction, u, first+lane, strides, dx, traces+lane*24*nf);
    }
}

} // namespace

void reconstruct_two_cells(scheme reconstruction, const hydro::state_type& u,
        int first, const std::array<int,3>& strides, double dx, double* traces) {
    reconstruct_cells<2>(reconstruction, u, first, strides, dx, traces);
}

void reconstruct_four_cells(scheme reconstruction, const hydro::state_type& u,
        int first, const std::array<int,3>& strides, double dx, double* traces) {
    reconstruct_cells<4>(reconstruction, u, first, strides, dx, traces);
}

void reconstruct_eight_cells(scheme reconstruction, const hydro::state_type& u,
        int first, const std::array<int,3>& strides, double dx, double* traces) {
    reconstruct_cells<8>(reconstruction, u, first, strides, dx, traces);
}

} // namespace unitiger_reconstruction

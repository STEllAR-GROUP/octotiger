#pragma once

// Fourth-order finite-volume gravity sources, Hanawa & Mullen (2025),
// equations (62) and (64). All inputs are volume or surface averages.
#ifdef __CUDACC__
#define OCTOTIGER_HM_INLINE __host__ __device__ __forceinline__
#else
#define OCTOTIGER_HM_INLINE inline
#endif

namespace octotiger::hanawa {
template<int width, int axis>
inline constexpr int stride = axis == 0 ? width * width : axis == 1 ? width : 1;

template<int s>
OCTOTIGER_HM_INLINE double surface_field(const double* phi, double inv_h) {
    // phi is the right cell at the face. Taking differences first removes a
    // constant potential before scaling the four-cell gradient.
    return (15.0 * (phi[-s] - phi[0]) - (phi[-2*s] - phi[s])) * (inv_h / 12.0);
}

struct direction_source {
    double force, work, moment_a, moment_b;
};

template<int s, int pt, int rt, int mt, int ms>
OCTOTIGER_HM_INLINE double transverse(const double* p, const double* rho, const double* m,
        double inv_h, double pair, double& force48, double& work96) {
    const double upper = (p[pt-s] - p[pt+s]) * inv_h;
    const double lower = (p[-pt-s] - p[-pt+s]) * inv_h;
    force48 += (rho[rt] - rho[0]) * (upper - pair) + (rho[0] - rho[-rt]) * (pair - lower);
    work96 += (m[mt] - m[-mt]) *
        (surface_field<s>(p+pt, inv_h) - surface_field<s>(p-pt, inv_h));
    work96 += (m[ms+mt] - m[ms-mt]) *
        (surface_field<s>(p+s+pt, inv_h) - surface_field<s>(p+s-pt, inv_h));
    return rho[rt] * upper - rho[-rt] * lower;
}

template<int d, int n, int rho_width=n+6>
OCTOTIGER_HM_INLINE direction_source source(const double* p, const double* rho, const double* m,
        double inv_h, double h) {
    constexpr int a = (d+1)%3, b = (d+2)%3;
    constexpr int s = stride<n+6,d>, rs = stride<rho_width,d>, ms = stride<n+3,d>;
    const double left = (p[-s] - p[0]) * inv_h;
    const double right = (p[0] - p[s]) * inv_h;
    const double pair = left + right;
    const double outer = ((p[-2*s] - p[-s]) + (p[s] - p[2*s])) * inv_h;
    double force48 = 4.0 * rho[0] * (7.0 * pair - outer)
                   + 2.0 * (rho[rs] - rho[-rs]) * (right - left);
    const double inner_work = m[0] * surface_field<s>(p, inv_h)
                            + m[ms] * surface_field<s>(p+s, inv_h);
    double work96 = 4.0 * (13.0 * inner_work - m[-ms] * surface_field<s>(p-s, inv_h)
                           - m[2*ms] * surface_field<s>(p+2*s, inv_h));
    // First moments supply the subcell part of <r x rho g>. In rotating
    // coordinates its z component also converts transport work to inertial work.
    const double ma = transverse<s,stride<n+6,a>,stride<rho_width,a>,stride<n+3,a>,ms>(
        p, rho, m, inv_h, pair, force48, work96);
    const double mb = transverse<s,stride<n+6,b>,stride<rho_width,b>,stride<n+3,b>,ms>(
        p, rho, m, inv_h, pair, force48, work96);
    return {force48 / 48.0, work96 / 96.0, mb * (h / 48.0), -ma * (h / 48.0)};
}
} // namespace octotiger::hanawa
#undef OCTOTIGER_HM_INLINE

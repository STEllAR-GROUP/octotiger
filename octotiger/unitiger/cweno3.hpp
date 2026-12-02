// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/cweno_jacobian.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace unitiger_weno {

// The bits in point give the signs of the transverse coordinates in ascending
// axis order. Both cells sharing a face use the same transverse signs.
constexpr double gauss_offset = 0.2886751345948128822545743902509787;

template<int D>
constexpr double gauss_coordinate(int axis, int side, int point, int component) {
    if (component == axis) return side ? 0.5 : -0.5;
    const int bit = component < axis ? component : component-1;
    return (point & (1 << bit)) ? gauss_offset : -gauss_offset;
}

namespace detail {

// Stack scratch is overwritten before use in Release. Poison every scalar
// (also in nested arrays) in Debug so a missed stencil assignment is visible.
template<class T, std::size_t N>
struct scratch : std::array<T,N> {
    scratch() {
#ifndef NDEBUG
        poison(static_cast<std::array<T,N>&>(*this));
#endif
    }
private:
#ifndef NDEBUG
    template<class V>
    static void poison(V& v) {
        if constexpr (std::is_floating_point_v<V>) v = std::numeric_limits<V>::signaling_NaN();
        else if constexpr (std::is_integral_v<V>) v = static_cast<V>(~V(0));
        else if constexpr (std::is_assignable_v<V&, double>) v = std::numeric_limits<double>::signaling_NaN();
        else for (auto& element : v) poison(element);
    }
#endif
};

template<int D>
constexpr int coefficients = 2*D + D*(D-1)/2;

// a[0..D), b[D..2D), then c_xy, c_xz, c_yz in lexicographic order.
template<int D>
constexpr int mixed(int i, int j) {
    if (j < i) return mixed<D>(j, i);
    return 2*D + i*(2*D-i-1)/2 + j-i-1;
}

template<int D, class T = double>
using polynomial = std::array<T, coefficients<D>>;

template<int D, class T = double>
struct weights {
    T central;                     // twice the central nonlinear weight
    std::array<T,D> directional;  // signed sum over plane weights per axis
};

template<int D, class T, class Valid>
weights<D,T> combine_indicators(T central_beta,
        const std::array<std::array<T,2>,D>& axial_beta, T epsilon, Valid valid) {
    using std::min;
    constexpr int planes = 1 << D;
    const T central_den = epsilon + central_beta;
    T smallest = central_den;
    scratch<T,planes> den;
    for (int s = 0; s < planes; ++s) {
        T b = epsilon;
        for (int d = 0; d < D; ++d) b += axial_beta[d][(s >> d) & 1];
        den[s] = b;
        smallest = min(smallest, b);
    }
    if (!valid(smallest))
        throw std::runtime_error("Invalid CWENO3 smoothness indicators");

    // Scale all alphas by a common factor. The central linear weight is
    // 1/2, and each plane's is 1/(2*planes).
    const T ratio = smallest/central_den;
    const T wc = planes*ratio*ratio;
    T sum = wc;
    std::array<T,D> signed_sum;
    signed_sum.fill(T(0.0));
    for (int s = 0; s < planes; ++s) {
        const T r = smallest/den[s], w = r*r;
        sum += w;
        for (int d = 0; d < D; ++d) signed_sum[d] += (s & (1 << d)) ? w : -w;
    }
    const T inv = 1.0/sum;
    for (auto& w : signed_sum) w *= inv;
    return {2*wc*inv, signed_sum};
}

// Evaluate the blended zero-mean polynomial on every face. At the Gauss
// points only the normal pure quadratic survives, with factor 1/6.
template<int D, class T, class Emit>
void face_differences(polynomial<D,T> q, const weights<D,T>& weight, Emit emit) {
    for (int d = 0; d < D; ++d) q[d] += weight.directional[d]*q[D+d];
    for (int k = D; k < coefficients<D>; ++k) q[k] *= weight.central;
    for (int axis = 0; axis < D; ++axis) {
        for (int side = 0; side < 2; ++side) {
            const double normal = side ? 0.5 : -0.5;
            const T base = normal*q[axis] + q[D+axis]/6.0;
            if constexpr (D == 1) {
                emit(axis, side, 0, base);
            } else {
                const int t = axis == 0 ? 1 : 0;
                const T t1 = gauss_offset*(q[t] + normal*q[mixed<D>(axis,t)]);
                if constexpr (D == 2) {
                    emit(axis, side, 0, base-t1);
                    emit(axis, side, 1, base+t1);
                } else {
                    const int v = 3-axis-t;
                    const T t2 = gauss_offset*(q[v] + normal*q[mixed<D>(axis,v)]);
                    const T cross = q[mixed<D>(t,v)]/12.0;
                    emit(axis, side, 0, (base-t2) - (t1-cross));
                    emit(axis, side, 1, (base-t2) + (t1-cross));
                    emit(axis, side, 2, (base+t2) - (t1+cross));
                    emit(axis, side, 3, (base+t2) + (t1+cross));
                }
            }
        }
    }
}

template<int D, class Emit>
void quadratic_child_differences(polynomial<D> q, const weights<D,double>& weight, Emit emit) {
    for (int d = 0; d < D; ++d) q[d] += weight.directional[d]*q[D+d];
    for (int s = 0; s < (1<<D); ++s) {
        double departure = 0;
        for (int i = 0; i < D; ++i) {
            const double xi = s & (1 << i) ? 0.25 : -0.25;
            departure += xi*q[i];
            for (int j = i+1; j < D; ++j) {
                const double y = s & (1 << j) ? 0.25 : -0.25;
                departure += xi*y*weight.central*q[detail::mixed<D>(i,j)];
            }
        }
        emit(s,departure);
    }
}

// Apply the target cell's frozen primitive Jacobian and nondimensionalization
// to each conserved coefficient column. A shared blend then commutes with
// the inverse transformation, so the face states can be evaluated in U.
template<int D, class Phys, class Mean, class Coefficients, class Accumulate>
double for_scaled_components(const Mean& mean, const Coefficients& q, int nf,
        Accumulate&& add_indicator) {
    const double rho = mean[Phys::rho_i], energy = mean[Phys::egas_i], tau = mean[Phys::tau_i];
    if (!(rho > 0.0 && std::isfinite(rho))) throw std::domain_error("Invalid CWENO target density");
    const double inv_rho = 1.0/rho, gamma = Phys::fgamma_;
    detail::scratch<double,D> velocity;
    double kinetic = 0;
    for (int d = 0; d < D; ++d) {
        const double m = mean[Phys::sx_i+d];
        velocity[d] = m*inv_rho;
        kinetic += 0.5*m*velocity[d];
    }
    const double internal = energy-kinetic;
    if (Phys::A_!=0. || Phys::IPR_RC_!=0.) {
        const auto eos=unitiger_eos::recover<Phys>(rho,internal,energy,tau,
            unitiger_eos::gas_coefficient<Phys>(mean,nf));
        if (!(eos.p>0. && eos.sound2>0. && std::isfinite(eos.sound2)))
            throw std::domain_error("Invalid nonideal CWENO donor thermodynamics");
        project_eos_components<D,Phys>(mean,q,nf,velocity,inv_rho,kinetic*inv_rho,eos,add_indicator);
        return internal;
    }
    const bool dual = internal <= Phys::de_switch_1*energy;
    const double pressure = (gamma-1.0)*(dual ? std::pow(tau,gamma) : internal);
    if (!(pressure > 0.0 && std::isfinite(pressure) && tau >= 0.0))
        throw std::domain_error("Invalid CWENO target pressure or entropy tracer");
    const double inv_c = 1.0/std::sqrt(gamma*pressure*inv_rho);
    const double specific_kinetic = kinetic*inv_rho;
    const double internal_scale = dual ? std::max(pressure/(gamma-1.0), std::abs(energy)) : pressure/(gamma-1.0);
    project_components<D,Phys>(mean, q, nf, velocity, inv_rho, specific_kinetic,
        inv_rho*inv_c, 1.0/internal_scale, dual, add_indicator);
    return internal;
}

// Specific tracer, potential, and velocity are bounded on the one-cell
// stencil surrounding a cold donor. All CWENO orders use these samples.
template<int D,class Phys,class T>
struct cold_face_bounds {
    static constexpr int first=Phys::tau_i, end=Phys::sx_i+D;
    T density_min;
    scratch<T,end-first> low,high;

    template<class Read>
    cold_face_bounds(const std::array<int,D>& stride,Read read) {
        using std::min;
        using std::max;
        density_min=read(Phys::rho_i,0);
        const T inv=T(1.)/density_min;
        for (int f=first; f<end; ++f) low[f-first]=high[f-first]=read(f,0)*inv;
        const auto sample=[&](int offset) {
            const T rho=read(Phys::rho_i,offset), irho=T(1.)/rho;
            density_min=min(density_min,rho);
            for (int f=first; f<end; ++f) {
                const T specific=read(f,offset)*irho;
                low[f-first]=min(low[f-first],specific);
                high[f-first]=max(high[f-first],specific);
            }
        };
        for (int d=0; d<D; ++d) {
            sample(-stride[d]);
            sample(stride[d]);
        }
        if constexpr (D>1) {
            for (int corner=0; corner<(1<<D); ++corner) {
                int offset=0;
                for (int d=0; d<D; ++d) offset+=corner&(1<<d) ? stride[d] : -stride[d];
                sample(offset);
            }
        }
    }

    T bounded(int f,T r,T value) const {
        using std::min;
        using std::max;
        return min(max(value,r*low[f-first]),r*high[f-first]);
    }
};

template<class Phys,class Mean,class Differences>
double linear_positivity_scale(const Mean& mean,const Differences& difference,int nf,int nodes) {
    const double tau=mean[Phys::tau_i];
    double theta=1.;
    for (int point = 0; point < nodes; ++point) {
        const auto du = [&](int f) { return difference(point,f); };
        const auto constrain = [&](int f, bool positive) {
            if (du(f) < 0.0 && (positive ? mean[f]+theta*du(f) <= 0.0 : mean[f]+theta*du(f) < 0.0)) {
                constexpr double margin = 1.0 - 8.0*std::numeric_limits<double>::epsilon();
                theta = std::min(theta, std::max(0.0, -margin*mean[f]/du(f)));
            }
        };
        constrain(Phys::rho_i, true);
        constrain(Phys::tau_i, tau > 0.0);
        for (int f = Phys::spc_i; f < nf; ++f) constrain(f, false);
    }
    return theta;
}

template<int D, class Phys, bool Children = false, class Mean, class Differences, class Store, class Bounds = std::nullptr_t>
void store_admissible_points(const Mean& mean, const Differences& difference, int nf,
        double internal, Store&& store, Bounds get_bounds=nullptr) {
    constexpr int groups = Children ? 1 : 2*D;
    constexpr int points = Children ? 1 << D : 1 << (D-1), nodes = groups*points;
    const double rho = mean[Phys::rho_i], energy = mean[Phys::egas_i], tau = mean[Phys::tau_i];
    // One theta for the entire polynomial preserves its mean and all linear
    // identities (including species closure). Start with the linear density
    // and tracer constraints; then check the concave internal energy.
    double theta = 1.0;
    const bool nonideal=Phys::A_!=0. || Phys::IPR_RC_!=0.;
    const double floor=Phys::A_!=0. ? unitiger_eos::cold_curve<Phys>(rho).e : Phys::IPR_eint_floor;
    if constexpr (!Children) {
        // On the cold EOS curve a conservative energy polynomial can cross
        // below e_cold(rho) even for a smooth density profile. Face values
        // use the EOS energy. The child means must still average to U.
        if (Phys::A_!=0. && internal-floor<=Phys::de_switch_1*energy) {
            theta=linear_positivity_scale<Phys>(mean,difference,nf,nodes);
            const auto bounds=get_bounds();
            // Enforce the local atmospheric density on the whole polynomial
            // so species still sum to density. No division by a tiny face
            // density is needed to limit its velocity or concentrations.
            for (int p=0; p<nodes; ++p) {
                const double dr=difference(p,Phys::rho_i);
                if (rho+theta*dr<bounds.density_min) {
                    const double margin=1.-8.*std::numeric_limits<double>::epsilon();
                    theta=std::min(theta,margin*(bounds.density_min-rho)/dr);
                }
            }
            const double mismatch=unitiger_eos::wd_trace_mismatch<Phys>(rho,internal-floor,tau);
            for (int p=0; p<nodes; ++p) {
                const auto value=[&](int f) {return mean[f]+theta*difference(p,f);};
                const double r=value(Phys::rho_i);
                double kinetic=0.;
                const double t=bounds.bounded(Phys::tau_i,r,value(Phys::tau_i));
                const auto save=[&](int f,double x){store(p/(2*points),(p/points)%2,p%points,f,x);};
                save(Phys::rho_i,r);
                save(Phys::tau_i,t);
                save(Phys::pot_i,bounds.bounded(Phys::pot_i,r,value(Phys::pot_i)));
                for (int d=0; d<D; ++d) {
                    const int f=Phys::sx_i+d;
                    const double m=bounds.bounded(f,r,value(f));
                    save(f,m);
                    kinetic+=(0.5*m)*(m/r);
                }
                save(Phys::egas_i,unitiger_eos::wd_trace_energy<Phys>(r,kinetic,t,mismatch));
                for (int f=Phys::sx_i+D; f<nf; ++f) save(f,value(f));
            }
            return;
        }
    }
    const double deficit=nonideal && internal<floor ? (internal-floor)/rho : 0.;
    double upper_floor=Phys::IPR_eint_floor;
    if (Phys::A_!=0.) {
        double max_rho=rho;
        for (int p=0; p<nodes; ++p) max_rho=std::max(max_rho,rho+difference(p,Phys::rho_i));
        upper_floor=unitiger_eos::cold_curve<Phys>(max_rho).e;
    }
    const auto admissible=[&](double r,double ei,double e,double t) {
        if (nonideal) return unitiger_eos::admissible_trace<Phys>(r,ei,e,deficit,upper_floor);
        return std::isfinite(ei) && (ei>0. || internal<=0.) && (ei>Phys::de_switch_1*e || t>0.);
    };
    // The bitwise reductions test independent Gauss nodes in parallel. Only
    // a rejected polynomial needs the sequential common-theta limiter.
    if constexpr (D == 3) {
        int rejected = 0;
        for (int p = 0; p < nodes; ++p) {
            const double r = rho+difference(p,Phys::rho_i), t = tau+difference(p,Phys::tau_i);
            rejected |= !(r > 0.0) | (tau > 0.0 ? !(t > 0.0) : !(t >= 0.0));
        }
        for (int f = Phys::spc_i; f < nf; ++f) {
            for (int p = 0; p < nodes; ++p) rejected |= !(mean[f]+difference(p,f) >= 0.0);
        }
        // Check linear bounds first so a nonpositive density never reaches
        // the kinetic-energy division in an unlimited trial state.
        if (rejected == 0) {
            for (int p = 0; p < nodes; ++p) {
                const double point_rho = rho+difference(p,Phys::rho_i);
                const double e = energy+difference(p,Phys::egas_i);
                double kinetic = 0.0;
                for (int d = 0; d < D; ++d) {
                    const double m = mean[Phys::sx_i+d]+difference(p,Phys::sx_i+d);
                    kinetic += (0.5*m)*(m/point_rho);
                }
                const double ei = e-kinetic;
                rejected |= !admissible(point_rho,ei,e,tau+difference(p,Phys::tau_i));
            }
        }
        if (rejected == 0) {
            for (int face = 0; face < groups; ++face)
                for (int f = 0; f < nf; ++f)
                    for (int p = 0; p < points; ++p)
                        store(face/2, face%2, p, f, mean[f]+difference(face*points+p,f));
            return;
        }
    }
    theta=linear_positivity_scale<Phys>(mean,difference,nf,nodes);
    for (int point = 0; point < nodes; ++point) {
        const auto du = [&](int f) { return difference(point,f); };
        while (theta > 0.0) {
            const double point_rho = rho+theta*du(Phys::rho_i);
            const double e = energy+theta*du(Phys::egas_i);
            double ke = 0.0;
            for (int d = 0; d < D; ++d) {
                const double m = mean[Phys::sx_i+d]+theta*du(Phys::sx_i+d);
                ke += (0.5*m)*(m/point_rho);
            }
            const double ei = e-ke;
            if (point_rho>0. && admissible(point_rho,ei,e,tau+theta*du(Phys::tau_i))) break;
            theta *= 0.5;
        }
    }
    for (int face = 0; face < groups; ++face) {
        for (int f = 0; f < nf; ++f) {
            for (int p = 0; p < points; ++p)
                store(face/2, face%2, p, f, mean[f]+theta*difference(face*points+p,f));
        }
    }
}

} // namespace detail

// Target, 2*D axial neighbors, and the 2^D corners (corners add no
// new neighbors in 1D). The states and polynomial coefficients are finite-
// volume quantities in conserved variables, including the auxiliary fields.
template<int D, class Phys, bool Children = false, class State, class Store>
void reconstruct_cell(const State& u, int center, const std::array<int,D>& stride,
        double h, Store&& store) {
    static_assert(D >= 1 && D <= 3);
    constexpr int planes = 1 << D, points = 1 << (D-1);
    constexpr int nc = detail::coefficients<D>;
    constexpr int nodes = Children ? std::max(planes,nc) : 2*D*points;
#ifdef OCTOTIGER_MAX_NUMBER_FIELDS
    constexpr int max_fields = std::max(Phys::spc_i + 5, OCTOTIGER_MAX_NUMBER_FIELDS);
#else
    constexpr int max_fields = Phys::spc_i + 5;
#endif
    const int nf = static_cast<int>(u.size());
    if (nf < Phys::spc_i || nf > max_fields)
        throw std::runtime_error("CWENO3 state exceeds the configured hydro field layout");

    detail::scratch<int,planes> corner;
    if constexpr (D >= 2) {
        for (int s = 0; s < planes; ++s) {
            int i = center;
            for (int d = 0; d < D; ++d) i += (s & (1 << d)) ? stride[d] : -stride[d];
            corner[s] = i;
        }
    }

    detail::scratch<double,max_fields> mean;
    // Face differences replace the polynomial coefficients after weighting.
    // Each field's four Gauss values then occupy consecutive doubles.
    static_assert(nodes >= nc);
    detail::scratch<std::array<double,nodes>,max_fields> q;
    for (int f = 0; f < nf; ++f) {
        const auto& field = u[f];
        mean[f] = field[center];
        for (int d = 0; d < D; ++d) {
            const double lo = mean[f] - field[center-stride[d]];
            const double hi = field[center+stride[d]] - mean[f];
            q[f][d] = 0.5*(hi+lo);
            q[f][D+d] = 0.5*(hi-lo);
        }
        if constexpr (D >= 2) {
            detail::scratch<double,planes> delta;
            for (int s = 0; s < planes; ++s) delta[s] = field[corner[s]] - mean[f];
            for (int i = 0; i < D; ++i) {
                for (int j = i+1; j < D; ++j) {
                    double sum = 0;
                    for (int s = 0; s < planes; ++s)
                        sum += (((s >> i) ^ (s >> j)) & 1) ? -delta[s] : delta[s];
                    q[f][detail::mixed<D>(i,j)] = sum/planes;
                }
            }
        }
    }

    // The frozen Jacobian J0 is linear, so it commutes with every stencil
    // sum forming Qopt and the planes. Apply J0 to each polynomial coefficient
    // for indicators, then use the common weights on the conserved columns.
    // This is exactly J0^{-1} of the blended primitive polynomial, without
    // another transformation per output node.
    std::array<std::array<double,2>,D> axial_beta{};
    double central_beta = 0.0;
    const auto add_indicator = [&](auto component) {
        for (int d = 0; d < D; ++d) {
            const double a = component(d), b = component(D+d);
            // Corrected Qc has slope a and doubled quadratic coefficients.
            // The left and right one-sided slopes are respectively a-b, a+b.
            central_beta += a*a + (52.0/3.0)*b*b;
            axial_beta[d][0] += (a-b)*(a-b);
            axial_beta[d][1] += (a+b)*(a+b);
        }
        for (int k = 2*D; k < nc; ++k) {
            const double c = component(k);
            central_beta += (14.0/3.0)*c*c;
        }
    };
    const double internal = detail::for_scaled_components<D,Phys>(mean, q, nf, add_indicator);
    const auto weights = detail::combine_indicators<D>(central_beta, axial_beta, h,
        [](double den) { return den > 0.0 && std::isfinite(den); });
    for (int f = 0; f < nf; ++f) {
        detail::scratch<double,nc> modes;
        std::copy_n(q[f].begin(), nc, modes.begin());
        if constexpr (Children) {
            detail::quadratic_child_differences<D>(modes,weights,[&](int s,double v) { q[f][s] = v; });
        } else detail::face_differences<D>(modes, weights, [&](int axis,int side,int point,double v) {
            q[f][(2*axis+side)*points+point] = v;
        });
    }

    detail::store_admissible_points<D,Phys,Children>(mean,
        [&](int point, int f) { return q[f][point]; }, nf, internal, store,[&] {
            return detail::cold_face_bounds<D,Phys,double>(stride,
                [&](int f,int off) {return u[f][center+off];});
        });
}

} // namespace unitiger_weno

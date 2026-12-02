// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/cweno3.hpp"
#include "octotiger/unitiger/cweno4.hpp"
#include "octotiger/unitiger/cweno_face4.hpp"
#include "octotiger/unitiger/hydro_impl/reconstruct.hpp"
#include "octotiger/unitiger/reconstruction_scheme.hpp"
#include "octotiger/unitiger/riemann_flux.hpp"
#include "octotiger/unitiger/riemann_hllc_simd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

namespace unitiger_reconstruction {

template<int D>
struct stage_capture {
    hydro::recon_type<D> gauss;
    const hydro::recon_type<D>* traces = nullptr;
};

namespace detail {

template<int D, int N, int points>
void prepare_capture(stage_capture<D>& capture, int nf) {
    // face order matches geo.get_indexes() for each normal. Store only
    // traces actually submitted to the Riemann solver, without padding.
    constexpr int faces = (N+1) * (D == 3 ? N*N : D == 2 ? N : 1);
    capture.gauss.resize(nf);
    for (auto& field : capture.gauss) {
        field.resize(2*D*points);
        for (auto& trace : field) {
            trace.clear();
            trace.reserve(faces);
        }
    }
    capture.traces = &capture.gauss;
}

// All pointwise solvers see the same rotating frame and reduce CFL bounds
// at the position where their left and right states were sampled.
template<int D, class Solve, class Output>
void solve_point(const std::vector<double>& left, const std::vector<double>& right,
        int dim, std::array<double,D>& point, double omega, Output& output,
        Solve& solve, timestep_t& timestep) {
    std::array<double,D> grid_velocity{};
    if constexpr (D >= 2) {
        grid_velocity[0] = -omega*point[1];
        grid_velocity[1] = omega*point[0];
    }
    double am, ap;
    solve(left, right, dim, point, grid_velocity, output, am, ap);
    const double speed = std::max(-am, ap);
    if (speed > timestep.a) {
        timestep.a = speed;
        timestep.dim = dim;
        timestep.x = point[0];
        if constexpr (D > 1) timestep.y = point[1];
        if constexpr (D > 2) timestep.z = point[2];
        timestep.ul = left;
        timestep.ur = right;
    }
}

// Give the scalar Riemann solver direct access to the field entries of
// one face. A one-point quadrature needs no intermediate flux vector.
template<class Flux>
struct face_output {
    Flux& flux;
    int dim, cell;
    std::size_t fields;
    std::size_t size() const { return fields; }
    double& operator[](std::size_t field) const { return flux[dim][field][cell]; }
};

// q holds the actual cell primitives and a final independent E - kinetic
// entry. Pressure uses the donor EOS and its local dual-energy decision.
struct cell_primitive {
    double* q;
    bool dual;
};

template<int D, class Physics, class State>
void read_primitive(cell_primitive& sample, const State& u, int cell, int dim, bool ideal) {
    const int nf = static_cast<int>(u.size());
    double* q = sample.q;
    const double rho = u[Physics::rho_i][cell];
    if (!(rho > 0.0 && std::isfinite(rho)))
        throw std::domain_error("Unitiger minmod requires positive finite cell density");
    q[Physics::rho_i] = rho;
    const double inv_rho = 1.0/rho;
    for (int f = Physics::tau_i; f < nf; ++f) q[f] = u[f][cell]*inv_rho;
    // Match the moving-face Riemann solver's order of kinetic-energy terms.
    double transverse = 0.0;
    for (int d = 0; d < D; ++d) {
        const int f = Physics::sx_i+d;
        if (d != dim) transverse += (0.5*u[f][cell])*q[f];
    }
    const int normal = Physics::sx_i+dim;
    const double kinetic = (0.5*u[normal][cell])*q[normal] + transverse;
    const double energy = u[Physics::egas_i][cell];
    const double internal = energy-kinetic;
    q[nf] = internal;
    sample.dual = ideal && internal <= Physics::de_switch_1*energy;
    if (ideal) {
        const double thermal = sample.dual ? std::pow(u[Physics::tau_i][cell], Physics::fgamma_) : internal;
        q[Physics::egas_i] = (Physics::fgamma_-1.0)*thermal;
        if (!(q[Physics::egas_i] > 0.0 && std::isfinite(q[Physics::egas_i])))
            throw std::domain_error("Unitiger minmod requires positive finite cell pressure");
    } else {
        double gas = 0.0;
        if (Physics::IPR_RC_ != 0.0) {
            for (int f = Physics::spc_i; f < nf; ++f) gas += u[f][cell]/Physics::mu_[f-Physics::spc_i];
            gas *= Physics::IPR_IC_;
        }
        const auto state = unitiger_eos::recover<Physics>(rho, internal, energy, u[Physics::tau_i][cell], gas);
        q[Physics::egas_i] = state.p;
        sample.dual = state.dual;
        if (!(state.p > 0.0 && std::isfinite(state.sound2)))
            throw std::domain_error("Unitiger minmod requires a physical EOS donor");
    }
}

template<int D, class Physics>
void linear_trace(std::vector<double>& trace, const cell_primitive& lo, const cell_primitive& mid,
        const cell_primitive& hi, const hydro::state_type& u, int cell, double offset, int dim, bool ideal, bool minmod_two = false) {
    const int nf = static_cast<int>(u.size());
    const auto limited = [&](int f) {
        const double left = mid.q[f]-lo.q[f], right = hi.q[f]-mid.q[f];
        return mid.q[f] + offset*(minmod_two ? minmod(left,right) : minmod_theta(left,right,4.0/3.0));
    };
    if (trace.empty()) {
        for (int f = 0; f < nf; ++f) trace.push_back(limited(f));
    } else {
        // The donor samples and the output trace occupy separate storage.
        double* values = trace.data();
#if defined(__clang__)
#pragma clang loop vectorize(assume_safety)
#elif defined(__GNUC__)
#pragma GCC ivdep
#endif
        for (int f = 0; f < nf; ++f) values[f] = limited(f);
    }
    const double rho = trace[Physics::rho_i];
    const double pressure = trace[Physics::egas_i];
    const double inv_rho = 1.0/rho;
    for (int f = Physics::tau_i; f < nf; ++f) trace[f] *= rho;
    double transverse = 0.0;
    for (int d = 0; d < D; ++d) {
        const double m = trace[Physics::sx_i+d];
        if (d != dim) transverse += (0.5*m)*(m*inv_rho);
    }
    const double normal = trace[Physics::sx_i+dim];
    const double kinetic = (0.5*normal)*(normal*inv_rho) + transverse;
    const double gm1 = Physics::fgamma_-1.0;
    double species_mass = 0.0;
    for (int f = Physics::spc_i; f < nf; ++f) species_mass += trace[f];
    if (species_mass > 0.0 && species_mass != trace[Physics::rho_i]) {
        const double scale = trace[Physics::rho_i]/species_mass;
        for (int f = Physics::spc_i; f < nf; ++f) trace[f] *= scale;
    }
    if (Physics::A_!=0. && mid.dual) {
        const double donor_rho=mid.q[Physics::rho_i];
        const double thermal=mid.q[nf]-unitiger_eos::cold_curve<Physics>(donor_rho).e;
        const double mismatch=unitiger_eos::wd_trace_mismatch<Physics>(donor_rho,thermal,u[Physics::tau_i][cell]);
        trace[Physics::egas_i]=unitiger_eos::wd_trace_energy<Physics>(rho,kinetic,trace[Physics::tau_i],mismatch);
        return;
    }
    // Invert the pressure using the actual reconstructed composition. With
    // entropy recovery active, separately retain the limited conserved energy.
    double internal = pressure/gm1, cold = 0.0;
    bool physical = rho > 0.0;
    if (!ideal) {
        double sound2;
        const double q = unitiger_eos::gas_coefficient<Physics>(trace,nf);
        physical = unitiger_eos::from_pressure<Physics>(rho,pressure,q,internal,sound2);
        if (Physics::A_ != 0.0) cold = unitiger_eos::cold_curve<Physics>(rho).e;
    }
    if (mid.dual) {
        const double thermal = std::max(0.0, internal-cold);
        if (ideal && pressure == mid.q[Physics::egas_i]) trace[Physics::tau_i] = u[Physics::tau_i][cell];
        else trace[Physics::tau_i] = std::pow(thermal,1.0/Physics::fgamma_);
        internal = limited(nf);
    }
    const double energy = kinetic+internal;
    trace[Physics::egas_i] = energy;
    const bool dual = Physics::IPR_RC_ == 0.0 && (energy-kinetic-cold <= Physics::de_switch_1*energy);
    if (!physical || !std::isfinite(energy) || dual != mid.dual ||
            (Physics::IPR_RC_ != 0.0 && !unitiger_eos::admissible_internal<Physics>(rho,energy-kinetic,energy))) {
        for (int f = 0; f < nf; ++f) trace[f] = u[f][cell];
    }
}

// Each face packet lists tangential cells in xyz order, then field, then Gauss point.
template<int D,int N>
int tangential_index(const int* xyz,int axis) {
    int result=0;
    for (int d=0; d<D; ++d) if (d!=axis) result=result*N+xyz[d];
    return result;
}

template<int D,class Physics>
void project_subcold(std::vector<double>& trace) {
    const double rho=trace[Physics::rho_i];
    double kinetic=0.;
    for (int d=0; d<D; ++d) {
        const double m=trace[Physics::sx_i+d];
        kinetic+=(0.5*m)*(m/rho);
    }
    if (trace[Physics::egas_i]-kinetic<unitiger_eos::cold_curve<Physics>(rho).e)
        trace[Physics::egas_i]=unitiger_eos::wd_trace_energy<Physics>(
            rho,kinetic,trace[Physics::tau_i],0.);
}

template<bool Linear,int D,class Phys>
void midpoint_trace(std::vector<double>& trace,const hydro::state_type& u,int cell,int dim,int stride,
        int side,bool minmod_two,double* storage) {
    const int nf=static_cast<int>(u.size());
    if constexpr (Linear) {
        const bool ideal=Phys::A_==0. && Phys::IPR_RC_==0.;
        std::array<cell_primitive,3> ring;
        for (int i=0; i<3; ++i) {
            ring[i].q=storage+i*(nf+1);
            read_primitive<D,Phys>(ring[i],u,cell+(i-1)*stride,dim,ideal);
        }
        linear_trace<D,Phys>(trace,ring[0],ring[1],ring[2],u,cell,side ? .5 : -.5,dim,ideal,minmod_two);
    } else {
        trace.clear();
        for (const auto& field:u) trace.push_back(field[cell]);
        if (Phys::A_!=0.) project_subcold<D,Phys>(trace);
    }
}

template<bool linear, int D, int N, class Physics, int BW, class Flux, class Solve,class Peers=std::nullptr_t>
timestep_t midpoint_flux(const hydro::state_type& u,
        Flux& flux, const hydro::x_type& x, double omega, stage_capture<D>* capture, Solve select_face, bool minmod_two = false,const Peers& peers=nullptr) {
    using geo = cell_geometry<D,N,BW>;
    static_assert(BW >= (linear ? 2 : 1));
    const int nf = static_cast<int>(u.size());
    const double half_dx = 0.5*(x[0][geo::H_DNX] - x[0][0]);
    if (capture) prepare_capture<D,N,1>(*capture, nf);
    std::vector<double> left, right;
    left.reserve(nf);
    right.reserve(nf);
    // Four cells span both three-cell minmod stencils at an interface.
    // Reuse their primitive values as the interface moves along the line.
    std::unique_ptr<double[]> storage;
    if constexpr (linear) {
        storage.reset(new double[4*(nf+1)]);
#ifndef NDEBUG
        std::fill_n(storage.get(), 4*(nf+1), std::numeric_limits<double>::signaling_NaN());
#endif
    }
    timestep_t timestep{};
    for (int dim = 0; dim < D; ++dim) {
        const int stride = geo::H_DN[dim];
        const auto& faces = geo::midpoint_faces()[dim];
        const auto integrate = [&](int cell) {
            std::array<double,D> point;
            for (int d = 0; d < D; ++d) point[d] = x[d][cell];
            point[dim] -= half_dx;
            face_output<Flux> output{flux, dim, cell, u.size()};
            auto solve = select_face(cell, dim);
            solve_point<D>(left, right, dim, point, omega, output, solve, timestep);
            if (capture) {
                for (int f = 0; f < nf; ++f) {
                    capture->gauss[f][2*dim].push_back(left[f]);
                    capture->gauss[f][2*dim+1].push_back(right[f]);
                }
            }
        };
        const auto use_peer=[&](int cell) {
            if constexpr (!std::is_same_v<Peers,std::nullptr_t>) {
                int xyz[D];
                for (int d=0; d<D; ++d) xyz[d]=(cell/geo::H_DN[d])%geo::H_NX-BW;
                if (xyz[dim]==0 || xyz[dim]==N) {
                    const int side=xyz[dim]==N;
                    const auto& packet=peers[2*dim+side];
                    if (!packet.empty()) {
                        const int start=nf*tangential_index<D,N>(xyz,dim);
                        auto& exterior=side ? right : left;
                        exterior.assign(packet.begin()+start,packet.begin()+start+nf);
                        midpoint_trace<linear,D,Physics>(side ? left : right,u,cell-side*stride,dim,
                            stride,side,minmod_two,storage.get());
                        integrate(cell);
                        return true;
                    }
                }
            }
            return false;
        };
        if constexpr (linear) {
            const bool ideal = Physics::A_ == 0.0 && Physics::IPR_RC_ == 0.0;
            std::array<cell_primitive,4> ring;
            for (int slot = 0; slot < 4; ++slot) ring[slot].q = storage.get()+slot*(nf+1);
            int previous = -stride-1, first = 0;
            const auto visit = [&](int cell) {
                if (use_peer(cell)) {previous=-stride-1;return;}
                if (cell != previous+stride) {
                    first = 0;
                    for (int j = 0; j < 3; ++j)
                        read_primitive<D,Physics>(ring[j], u, cell+(j-2)*stride, dim, ideal);
                }
                auto& a = ring[first];
                auto& b = ring[(first+1)&3];
                auto& c = ring[(first+2)&3];
                auto& d = ring[(first+3)&3];
                read_primitive<D,Physics>(d, u, cell+stride, dim, ideal);
                linear_trace<D,Physics>(left, a, b, c, u, cell-stride, 0.5, dim, ideal, minmod_two);
                linear_trace<D,Physics>(right, b, c, d, u, cell, -0.5, dim, ideal, minmod_two);
                integrate(cell);
                previous = cell;
                first = (first+1)&3;
            };
            if (capture) {
                // Reference files use geometry order, including transverse rows.
                for (int cell : faces) visit(cell);
            } else {
                int inner = 1;
                for (int t = dim+1; t < D; ++t) inner *= N;
                for (std::size_t base = 0; base < faces.size(); base += (N+1)*inner) {
                    for (int line = 0; line < inner; ++line) {
                        const int start = faces[base+line];
                        for (int j = 0; j <= N; ++j) visit(start+j*stride);
                    }
                }
            }
        } else {
            for (int cell : faces) {
                if (use_peer(cell)) continue;
                if (left.empty()) {
                    for (const auto& field : u) {
                        left.push_back(field[cell-stride]);
                        right.push_back(field[cell]);
                    }
                } else {
                    for (int f = 0; f < nf; ++f) {
                        left[f] = u[f][cell-stride];
                        right[f] = u[f][cell];
                    }
                }
                if (Physics::A_!=0.) {
                    // A constant reconstruction already preserves any physical
                    // conservative state. A subcold donor uses its tracer EOS.
                    project_subcold<D,Physics>(left);
                    project_subcold<D,Physics>(right);
                }
                integrate(cell);
            }
        }
    }
    return timestep;
}

// Positive face traces wait until the next cell in that direction is reached.
// In xyz scan order this requires one yz plane, one z line, and one face.
template<int D, int N>
constexpr std::array<int,D+1> slab_offsets() {
    std::array<int,D+1> offset{};
    int size = 1;
    for (int d = D-1; d >= 0; --d) {
        offset[d] = offset[D];
        offset[D] += size;
        size *= N;
    }
    return offset;
}

// Pair scheduling can change the visit order between dimensions. Resolve
// equal speeds by the original cell/axis order, then the first Gauss point.
template<class Point, class Flux>
inline void finish_face4(const double* left, const double* right, int nf, int dim, int cell,
        const Point& point, int first, const double* point_flux, const double* speed,
        Flux& flux, timestep_t& timestep, int* best_face) {
    for (int f = 0; f < nf; ++f) {
        const double* v = point_flux + 4*f;
        flux[dim][f][cell] = 0.25*v[0] + 0.25*v[1] + 0.25*v[2] + 0.25*v[3];
    }
    // Keep the first maximizing Gauss point, as in the pointwise scan.
    const int q = std::max_element(speed,speed+4) - speed;
    const int face = cell*3+dim;
    if (speed[q] > timestep.a || (best_face && speed[q] == timestep.a && face < *best_face)) {
        if (best_face) *best_face = face;
        timestep.a = speed[q];
        timestep.dim = dim;
        timestep.x = point[0][first+q];
        timestep.y = point[1][first+q];
        timestep.z = point[2][first+q];
        timestep.ul.clear();
        timestep.ur.clear();
        timestep.ul.reserve(nf);
        timestep.ur.reserve(nf);
        for (int f = 0; f < nf; ++f) {
            timestep.ul.push_back(left[4*f+q]);
            timestep.ur.push_back(right[4*f+q]);
        }
    }
}

// Each field occupies four consecutive lanes in the trace slabs and flux scratch.
template<class Flux, class Solve>
void integrate_face4(const double* left, const double* right, int nf, int dim, int cell,
        const hydro::x_type& x, double dx, double omega, double* point_flux,
        Flux& flux, timestep_t& timestep, Solve& solve, int* best_face = nullptr) {
    unitiger_weno::detail::scratch<std::array<double,4>,3> point;
    unitiger_weno::detail::scratch<double,4> face_speed, speed;
    for (int d = 0; d < 3; ++d) {
        for (int q = 0; q < 4; ++q) {
            point[d][q] = x[d][cell] + dx*unitiger_weno::gauss_coordinate<3>(dim,0,q,d);
        }
    }
    for (int q = 0; q < 4; ++q)
        face_speed[q] = dim == 0 ? -omega*point[1][q] : dim == 1 ? omega*point[0][q] : 0.0;
    solve(left, right, nf, dim, point, face_speed, point_flux, speed);
    finish_face4(left,right,nf,dim,cell,point,0,point_flux,speed.data(),flux,timestep,best_face);
}

template<int D, int N, class Physics, bool face4 = false, int BW = OCTOTIGER_BW, class Flux, class Solve,class Peers=std::nullptr_t>
timestep_t weno_flux(scheme reconstruction, const hydro::state_type& u, Flux& flux, const hydro::x_type& x,
        double omega, stage_capture<D>* capture, Solve select_face, bool batch_cells = true,const Peers& peers=nullptr) {
    using geo = cell_geometry<D,N,BW>;
    static_assert(BW >= 2);
    constexpr int points = 1 << (D-1);
    constexpr auto offsets = slab_offsets<D,N>();
    constexpr auto strides = [] {
        std::array<int,D> result;
        for (int d = 0; d < D; ++d) result[d] = geo::H_DN[d];
        return result;
    }();
    const double dx = x[0][geo::H_DNX] - x[0][0];
    const int nf = static_cast<int>(u.size());
    const int face_size = points*nf;
    static_assert(!face4 || points == 4);
    const auto trace_index = [nf](int q, int f) {
        if constexpr (face4) return 4*f+q;
        else return q*nf+f;
    };
    const int batch = face4 && N >= 4 && batch_cells ? 4 : 1;
    const int trace_size = 2*D*face_size;
    const auto count = (offsets[D] + batch*2*D + (face4 ? 1 : 0))*face_size;
    std::unique_ptr<double[]> storage(new double[count]);
#ifndef NDEBUG
    std::fill_n(storage.get(), count, std::numeric_limits<double>::signaling_NaN());
#endif
    double* const batch_traces = storage.get() + offsets[D]*face_size;
    double* cell_traces = batch_traces;

    if (capture) prepare_capture<D,N,points>(*capture, nf);

    std::vector<double> left, right, point_flux;
    if constexpr (!face4) {
        left.reserve(nf);
        right.reserve(nf);
        point_flux.resize(nf);
    }
    timestep_t timestep{};
    const auto store_cell = [&](int axis, int side, int q, int f, double value) {
        cell_traces[(2*axis+side)*face_size+trace_index(q,f)] = value;
    };

    for (int i = -1; i <= N; ++i) {
        for (int j = D > 1 ? -1 : 0; j <= (D > 1 ? N : 0); ++j) {
            for (int k = D > 2 ? -1 : 0; k <= (D > 2 ? N : 0); ++k) {
                const int position[] = {i, j, k};
                const auto ghost = [=](int v) { return v < 0 || v == N; };
                if (ghost(i) + ghost(j) + ghost(k) > 1) continue;
                const int ghost_normal = ghost(i) ? 0 : ghost(j) ? 1 : ghost(k) ? 2 : -1;
                int cell = 0;
                for (int d = 0; d < D; ++d) cell += (position[d]+geo::H_BW)*strides[d];
                bool supplied=false;
                if constexpr (!std::is_same_v<Peers,std::nullptr_t>) {
                    if (ghost_normal>=0) {
                        const int side=position[ghost_normal]==N;
                        const auto& packet=peers[2*ghost_normal+side];
                        if (!packet.empty()) {
                            const int entry=face_size*tangential_index<D,N>(position,ghost_normal);
                            cell_traces=batch_traces;
                            auto* to=cell_traces+(2*ghost_normal+1-side)*face_size;
                            for (int f=0; f<nf; ++f) for (int q=0; q<points; ++q)
                                to[trace_index(q,f)]=packet[entry+points*f+q];
                            supplied=true;
                        }
                    }
                }
                if (!supplied) {
                    if constexpr (face4) {
                        // Physical k cells form independent contiguous rows, even
                        // when i or j denotes a boundary donor. Handle k ghosts
                        // and any short tail with the single-cell kernel.
                        if (batch == 4 && k >= 0 && k < N-N%4) {
                            const int lane = k%4;
                            if (lane == 0)
                                reconstruct_four_cells(reconstruction, u, cell, strides, dx, batch_traces);
                            cell_traces = batch_traces+lane*trace_size;
                        } else {
                            cell_traces = batch_traces;
                            reconstruct_face4(reconstruction, u, cell, strides, dx, cell_traces);
                        }
                    } else if (reconstruction == scheme::weno4) {
                        unitiger_weno::reconstruct_cell4<D,Physics>(u, cell, strides, dx, store_cell);
                    } else {
                        unitiger_weno::reconstruct_cell<D,Physics>(u, cell, strides, dx, store_cell);
                    }

                }
                for (int dim = 0; dim < D; ++dim) {
                    if (ghost_normal >= 0 && dim != ghost_normal) continue;
                    int slot = 0;
                    for (int t = dim+1; t < D; ++t) slot = slot*N + position[t];
                    double* waiting = storage.get() + (offsets[dim]+slot)*face_size;
                    if (position[dim] >= 0) {
                        auto solve = select_face(cell, dim);
                        const double* lower = cell_traces + 2*dim*face_size;
                        if constexpr (face4) {
                            double* batch_flux = batch_traces + batch*trace_size;
                            integrate_face4(waiting, lower, nf, dim, cell, x, dx, omega,
                                batch_flux, flux, timestep, solve);
                        } else {
                            for (int q = 0; q < points; ++q) {
                                left.assign(waiting+q*nf, waiting+(q+1)*nf);
                                right.assign(lower+q*nf, lower+(q+1)*nf);
                                std::array<double,D> point;
                                for (int d = 0; d < D; ++d)
                                    point[d] = x[d][cell] + dx*unitiger_weno::gauss_coordinate<D>(dim,0,q,d);
                                solve_point<D>(left, right, dim, point, omega, point_flux, solve, timestep);
                                for (int f = 0; f < nf; ++f) {
                                    const double weighted = point_flux[f] / points;
                                    if (q == 0) flux[dim][f][cell] = weighted;
                                    else flux[dim][f][cell] += weighted;
                                }
                            }
                        }
                        if (capture) {
                            for (int q = 0; q < points; ++q) {
                                const int trace = 2*(dim*points+q);
                                for (int f = 0; f < nf; ++f) {
                                    const int idx = trace_index(q,f);
                                    capture->gauss[f][trace].push_back(waiting[idx]);
                                    capture->gauss[f][trace+1].push_back(lower[idx]);
                                }
                            }
                        }
                    }
                    if (position[dim] < N) {
                        std::copy_n(cell_traces + (2*dim+1)*face_size, face_size, waiting);
                    }
                }
            }
        }
    }
    return timestep;
}

inline auto four_point_solver(bool use_hll, unitiger_riemann::fallback_counts* counts,
        unitiger_riemann::energy_flux energy) {
    return [=](auto&... args) {
        if (use_hll) unitiger_riemann::hll_face4(args..., counts, energy);
        else unitiger_riemann::hllc_face4(args..., counts, energy);
    };
}

inline void reconstruct_group(scheme reconstruction,const hydro::state_type& u,int first,
        const std::array<int,3>& stride,double dx,int nf,int width,int length,double* out) {
    if (length==8) reconstruct_eight_cells(reconstruction,u,first,stride,dx,out);
    else if (length==4) reconstruct_four_cells(reconstruction,u,first,stride,dx,out);
    else if (length==2 && width>=2) reconstruct_two_cells(reconstruction,u,first,stride,dx,out);
    else for (int lane=0; lane<length; ++lane)
        reconstruct_face4(reconstruction,u,first+lane,stride,dx,out+lane*24*nf);
}

// Stream consecutive k cells as pairs. A transverse pair reads distinct slab
// slots. Along k, the second left trace comes directly from the first cell.
template<int N, int BW = OCTOTIGER_BW, class Flux, class Shock,class Peers=std::nullptr_t>
timestep_t paired_weno_flux(scheme reconstruction, const hydro::state_type& u, Flux& flux,
        const hydro::x_type& x, double omega, unitiger_riemann::fallback_counts* counts,
        stage_capture<3>* capture, simd_options simd, unitiger_riemann::energy_flux energy, Shock shock,const Peers& peers=nullptr) {
    using geo = cell_geometry<3,N,BW>;
    using unitiger_weno::detail::scratch;
    static_assert(BW >= 2 && geo::H_DNZ == 1);
    constexpr auto offsets = slab_offsets<3,N>();
    constexpr std::array<int,3> strides = {geo::H_DNX,geo::H_DNY,geo::H_DNZ};
    const bool pair_faces = simd.layout == hllc_layout::faces;
    const int cells_per_batch = std::min(N, std::max(simd.width, pair_faces ? 2 : 1));
    const int nf = static_cast<int>(u.size()), face_size = 4*nf, trace_size = 6*face_size;
    const int output_faces = pair_faces ? 2 : 1;
    const auto size = (offsets[3]+6*cells_per_batch+output_faces)*face_size;
    std::unique_ptr<double[]> storage(new double[size]);
#ifndef NDEBUG
    std::fill_n(storage.get(), size, std::numeric_limits<double>::signaling_NaN());
#endif
    double* const traces = storage.get()+offsets[3]*face_size;
    double* const point_flux = traces+cells_per_batch*trace_size;
    const double dx = x[0][strides[0]]-x[0][0];
    timestep_t timestep{};
    int best_face = std::numeric_limits<int>::max();
    if (capture) prepare_capture<3,N,4>(*capture, nf);

    for (int i = -1; i <= N; ++i) for (int j = -1; j <= N; ++j) {
        const bool ghost_i = i < 0 || i == N, ghost_j = j < 0 || j == N;
        if (ghost_i && ghost_j) continue;
        const int row = geo::to_index(i+geo::H_BW,j+geo::H_BW,geo::H_BW);
        const auto group = [&](int k, int length, int normal) {
            bool supplied=false;
            if constexpr (!std::is_same_v<Peers,std::nullptr_t>) {
                if (normal>=0) {
                    const int pos[]={i,j,k};
                    const int side=pos[normal]==N;
                    const auto& packet=peers[2*normal+side];
                    if (!packet.empty()) {
                        const int start=tangential_index<3,N>(pos,normal)*face_size;
                        for (int lane=0; lane<length; ++lane)
                            std::copy_n(packet.begin()+start+lane*face_size,face_size,
                                traces+(lane*6+2*normal+1-side)*face_size);
                        supplied=true;
                    }
                }
            }
            if (!supplied) reconstruct_group(reconstruction,u,row+k,strides,dx,nf,simd.width,length,traces);
            for (int b = 0; b < length; b += 2) {
                const bool pair = b+1 < length;
                const int cell = row+k+b;
                for (int dim = 0; dim < 3; ++dim) {
                    if (normal >= 0 && dim != normal) continue;
                    const int pos = dim == 0 ? i : dim == 1 ? j : k+b;
                    const int slot = dim == 0 ? j*N+k+b : dim == 1 ? k+b : 0;
                    double* const waiting = storage.get()+(offsets[dim]+slot)*face_size;
                    const double* const lower = traces+b*trace_size+2*dim*face_size;
                    const double* const upper = lower+face_size;
                    const std::array<const double*,2> left = {waiting, dim == 2 ? upper : waiting+face_size};
                    const std::array<const double*,2> right = {lower, pair ? lower+trace_size : nullptr};
                    if (pos >= 0) {
                        const bool first_hll = shock(cell, dim);
                        const bool second_hll = pair && shock(cell+1, dim);
                        if (pair && pair_faces && !first_hll && !second_hll) {
                            scratch<std::array<double,8>,3> point;
                            scratch<double,8> frame_speed, speed;
                            for (int d = 0; d < 3; ++d) for (int q = 0; q < 4; ++q) {
                                const double offset = dx*unitiger_weno::gauss_coordinate<3>(dim,0,q,d);
                                point[d][q] = x[d][cell]+offset;
                                point[d][4+q] = x[d][cell+1]+offset;
                            }
                            for (int q = 0; q < 8; ++q)
                                frame_speed[q] = dim == 0 ? -omega*point[1][q] : dim == 1 ? omega*point[0][q] : 0.0;
                            const std::array<double*,2> out = {point_flux,point_flux+face_size};
                            unitiger_riemann::hllc_face8(left,right,nf,dim,point,frame_speed,out,speed,counts,energy);
                            for (int p = 0; p < 2; ++p)
                                finish_face4(left[p],right[p],nf,dim,cell+p,point,4*p,out[p],
                                    speed.data()+4*p,flux,timestep,&best_face);
                        } else {
                            // Each half of a pair represents a different physical face.
                            for (int p = 0; p < (pair ? 2 : 1); ++p) {
                                auto solve4 = four_point_solver(p == 0 ? first_hll : second_hll, counts, energy);
                                integrate_face4(left[p],right[p],nf,dim,cell+p,x,dx,omega,point_flux,
                                    flux,timestep,solve4,&best_face);
                            }
                        }
                        if (capture) {
                            for (int p = 0; p < (pair ? 2 : 1); ++p) for (int q = 0; q < 4; ++q) {
                                const int trace = 2*(4*dim+q);
                                for (int f = 0; f < nf; ++f) {
                                    capture->gauss[f][trace].push_back(left[p][4*f+q]);
                                    capture->gauss[f][trace+1].push_back(right[p][4*f+q]);
                                }
                            }
                        }
                    }
                    if (pos < N) {
                        if (pair && dim == 2) std::copy_n(upper+trace_size,face_size,waiting);
                        else {
                            std::copy_n(upper,face_size,waiting);
                            if (pair) std::copy_n(upper+trace_size,face_size,waiting+face_size);
                        }
                    }
                }
            }
        };
        const int normal = ghost_i ? 0 : ghost_j ? 1 : -1;
        if (normal < 0) group(-1,1,2);
        for (int k = 0; k < N;) {
            const int available = std::min(cells_per_batch,N-k);
            const int length = available >= 8 ? 8 : available >= 4 ? 4 : available >= 2 ? 2 : 1;
            group(k,length,normal);
            k += length;
        }
        if (normal < 0) group(N,1,2);
    }
    return timestep;
}

} // namespace detail

template<int D, int N, class Physics, int BW, class Flux,class Peers=std::nullptr_t>
timestep_t weno_stage_flux(scheme reconstruction, unitiger_riemann::solver riemann,
        const hydro::state_type& u, Flux& f,
        hydro::x_type& x, double omega, unitiger_riemann::fallback_counts* counts = nullptr,
        stage_capture<D>* capture = nullptr, simd_options simd = {},
        unitiger_riemann::energy_flux energy = unitiger_riemann::energy_flux::gas_plus_potential,
        bool minmod_two = false,const Peers& peers=nullptr) {
    if ((BW<3 && reconstruction==scheme::weno4) || (BW<2 && reconstruction!=scheme::weno1))
        throw std::invalid_argument("Insufficient allocated halo for WENO reconstruction");
    auto legacy = [energy](int, int) {
        return [energy](auto&... args) { unitiger_riemann::legacy_weno_point<N,Physics>(args..., energy); };
    };
    const auto shock = unitiger_riemann::transverse_shock_faces<D,N,Physics,BW>(riemann, u);
    const auto hllc = [&](int cell, int dim) {
        return unitiger_riemann::point_solver<D,Physics>(shock(cell, dim), counts, energy);
    };
    if (reconstruction == scheme::weno1 || reconstruction == scheme::weno2) {
        const auto midpoint = [&](auto solve) {
            if (reconstruction == scheme::weno1)
                return detail::midpoint_flux<false,D,N,Physics,BW>(u, f, x, omega, capture, solve,minmod_two,peers);
            if constexpr (BW >= 2)
                return detail::midpoint_flux<true,D,N,Physics,BW>(u, f, x, omega, capture, solve, minmod_two,peers);
            else throw std::logic_error("WENO2 needs two ghost layers");
        };
        return riemann == unitiger_riemann::solver::legacy ? midpoint(legacy) : midpoint(hllc);
    }
    if constexpr (BW == 1) {
        throw std::logic_error("CWENO needs at least two ghost layers");
    } else {
        if (riemann == unitiger_riemann::solver::legacy)
            return detail::weno_flux<D,N,Physics,false,BW>(reconstruction, u, f, x, omega, capture, legacy,false,peers);
        if constexpr (D == 3 && std::is_same_v<Physics, physics<3>>) {
            if (simd.width == 0 || simd.layout == hllc_layout::automatic)
                simd = resolve_simd(reconstruction, simd.width, simd.layout);
            if (simd.width == 8 || simd.width == 2 || simd.layout == hllc_layout::faces)
                return detail::paired_weno_flux<N,BW>(reconstruction,u,f,x,omega,counts,capture,simd,energy,shock,peers);
            auto solve = [&](int cell, int dim) { return detail::four_point_solver(shock(cell, dim), counts, energy); };
            return detail::weno_flux<D,N,Physics,true,BW>(reconstruction, u, f, x, omega, capture, solve, simd.width != 1,peers);
        } else {
            return detail::weno_flux<D,N,Physics,false,BW>(reconstruction, u, f, x, omega, capture, hllc,false,peers);
        }
    }
}

template<int D, int N, class Physics, class Flux>
timestep_t stage_flux(scheme reconstruction, unitiger_riemann::solver riemann,
        hydro_computer<D,N,Physics>& computer, const hydro::state_type& u, Flux& f,
        hydro::x_type& x, double omega, unitiger_riemann::fallback_counts* counts = nullptr,
        stage_capture<D>* capture = nullptr, simd_options simd = {},
        unitiger_riemann::energy_flux energy = unitiger_riemann::energy_flux::gas_plus_potential,
        bool minmod_two = false) {
    if (reconstruction == scheme::legacy) {
        const auto& q = computer.reconstruct(u, x, omega);
        if (capture) capture->traces = &q;
        return unitiger_riemann::flux(riemann, computer, u, q, f, x, omega, counts, energy);
    }
    return weno_stage_flux<D,N,Physics,OCTOTIGER_BW>(reconstruction,riemann,u,f,x,omega,
        counts,capture,simd,energy,minmod_two);

}

} // namespace unitiger_reconstruction

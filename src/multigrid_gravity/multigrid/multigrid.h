// Adapted from dmarce1/AstroHydro_AMR_MPI, revision 447b14372420.
#pragma once

#include "../array3d.h"
#include "../oct_node/oct_node.h"
#include "../virtual_process.h"
#include "fourth_order.hpp"

#include <memory>
#include <mpi.h>
#include <vector>

namespace octotiger::multigrid::detail {

class MultiGrid : public OctNode, public VirtualProcess<MultiGrid> {
    friend class FourthOrderHalo;
    using Grid = Array3d<Real, PNX, PNX, PNX>;
    struct AmrFace {
        int face;
        int child_rank;
        int child_id;
        Vector<int, 3> lo, hi;
    };
    static const ifunc_t cycle_stages[], halo_stages[];
    static bool types_initialized;
    static MPI_Datatype MPI_send_bnd1_t[6], MPI_recv_bnd1_t[6];
    static MPI_Datatype MPI_send_bnd2_t[6], MPI_recv_bnd2_t[6];
    static MPI_Datatype MPI_comm_child_t[8], MPI_rhs_child_t[8], MPI_prolong_child_t[8];
    static void MPI_datatypes_init();
    Real dx;
    // Sources and the smoothing RHS occupy interiors. Face accelerations
    // need one extra plane only along their own normal.
    template<int NX, int NY, int NZ>
    class InteriorField : public Array3d<Real, NX, NY, NZ> {
        using Base = Array3d<Real, NX, NY, NZ>;
    public:
        using Base::Base;
        Real& operator()(int i, int j, int k) { return Base::operator()(i - 1, j - 1, k - 1); }
        Real operator()(int i, int j, int k) const { return Base::operator()(i - 1, j - 1, k - 1); }
    };
    static constexpr int N = PNX - 2;
    // Only the owner holds grid cells, outstanding messages or AMR face maps.
    struct Workspace {
        std::unique_ptr<FourthField> wide;
        Real* stage = nullptr;
        Grid phi{true}, dphi{true};
        InteriorField<N,N,N> S{true};
        InteriorField<N,N+1,N> correction_rhs{true};
        InteriorField<N,N,N+1> fz{true};
        // All correction sends have finished when the force phase begins.
        Grid& x_faces() { return dphi; }
        InteriorField<N,N+1,N>& y_faces() { return correction_rhs; }
        Real residual_sum;
        int cx, ax;
        std::vector<AmrFace> amr;
        std::vector<MPI_Request> amr_request;
        MPI_Request send_request[8], recv_request[8];
        std::vector<Real*> mpi_buffer;
    };
    std::unique_ptr<Workspace> local;
    int guard_proc(OctFace) const;

    void vdown_init_recv(int);
    void vdown_init_recv_wait(int);
    void vdown_init_compute(int);
    void vdown_init_adjust_send(int);
    void vdown_init_adjust_send_wait(int);
    void vdown_init_adjust_recv(int);
    void vdown_init_adjust_recv_wait(int);
    void vdown_init_send(int);
    void vdown_init_send_wait(int);
    void retire_dphi(int);
    void phi_children_recv(int);
    void phi_children_send(int);
    void phi_children_send_wait(int);
    void phi_children_recv_wait(int);
    void vup_init_recv_wait(int);
    void vup_init_recv(int);
    void relax_communicate(int);
    void relax_wait(int);
    void relax_begin_down_loop(int);
    void relax_end_down_loop(int);
    void relax_begin_up_loop(int);
    void relax_end_up_loop(int);
    void relax_compute(int);
    void vup_init_send_wait(int);
    void vup_init_send(int);
    void dphi_amr_boundary_communicate(int);
    void dphi_amr_boundary_wait(int);
    void correction_parent_halo(int);
    void phi_real_boundary_communicate(int);
    void phi_real_boundary_begin_loop(int);
    void phi_real_boundary_end_loop(int);
    void phi_real_boundary_wait(int);
    void phi_amr_boundary_communicate(int);
    void phi_amr_boundary_wait(int);
    void forces_compute(int);
    void forces_adjust_send(int);
    void forces_adjust_send_wait(int);
    void forces_adjust_recv(int);
    void forces_adjust_recv_wait(int);
    void residual_error_compute(int);
    template<class Octet>
    void send_octets(int message, Octet const& value);
    void exchange_axis(Grid& field, bool correction);
    void send_amr_faces(Grid const& field, int message);
    void wait_octets();
    void wait_amr_faces();
    void create_child(const ChildIndex&) override;
    virtual MultiGrid* new_octnode() const override = 0;

protected:
    static bool fourth_order;
    static bool volume_potential;
    static bool direct_defect;
    void set_stage_output(Real* target) { local->stage = target; }
    FourthField* wide() const { return local->wide.get(); }
    static void fourth_residual(FourthOrderHalo&);
    Real face_force(int axis, int i, int j, int k) const {
        if (direct_defect) {
            constexpr int w = N + 4;
            const auto* p = wide()->ptr() + (i + 1) + w * ((j + 1) + w * (k + 1));
            return hanawa_face(p, axis == 0 ? 1 : axis == 1 ? w : w * w, 1 / dx);
        }
        return axis == 0 ? get_fx(i,j,k) : axis == 1 ? get_fy(i,j,k) : get_fz(i,j,k);
    }
    // Coarse cells covered by a child are represented on the finer level.
    template<class F>
    void for_each_uncovered_cell(F&& visit) const {
        constexpr int half = N / 2;
        for (int octant = 0; octant < 8; ++octant) {
            if (get_child(octant)) continue;
            const int ib = 1 + (octant & 1) * half;
            const int jb = 1 + ((octant >> 1) & 1) * half;
            const int kb = 1 + ((octant >> 2) & 1) * half;
            for (int k = kb; k < kb + half; ++k)
                for (int j = jb; j < jb + half; ++j)
                    for (int i = ib; i < ib + half; ++i)
                        visit(i, j, k);
        }
    }
    void clear_potential() { local->phi = 0.0; }
    void allocate_arrays();
    static void prepare_blocks();
    static Real vcycle(FourthOrderHalo* halo = nullptr);
    static void exchange_potential();
    static bool check_for_refine();
    Real get_dx() const { return dx; }
    Real get_fx(int i, int j, int k) const { return local->dphi(i, j, k); }
    Real get_fy(int i, int j, int k) const { return local->correction_rhs(i, j, k); }
    Real get_fz(int i, int j, int k) const { return local->fz(i, j, k); }

public:
    static Real h0;
    static void release_mpi_types();
    MultiGrid();
    void init() override;
    void phi_calc_amr_bounds();
    Real xc(int i) const;
    Real yc(int j) const;
    Real zc(int k) const;
    void set_phi(int i, int j, int k, Real x) { local->phi(i, j, k) = x; }
    void set_source(int i, int j, int k, Real x) { local->S(i, j, k) = x; }
    Real get_phi(int i, int j, int k) const { return local->phi(i, j, k); }
    Real get_source(int i, int j, int k) const { return local->S(i, j, k); }
};

} // namespace octotiger::multigrid::detail

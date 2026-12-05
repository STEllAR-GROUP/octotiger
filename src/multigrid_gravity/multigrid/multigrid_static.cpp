// Adapted from dmarce1/AstroHydro_AMR_MPI, revision 447b14372420.
#include "multigrid.h"

#include <iterator>

namespace octotiger::multigrid::detail {

MPI_Datatype MultiGrid::MPI_send_bnd1_t[6], MultiGrid::MPI_recv_bnd1_t[6];
MPI_Datatype MultiGrid::MPI_send_bnd2_t[6], MultiGrid::MPI_recv_bnd2_t[6];
MPI_Datatype MultiGrid::MPI_comm_child_t[8], MultiGrid::MPI_rhs_child_t[8], MultiGrid::MPI_prolong_child_t[8];
bool MultiGrid::types_initialized = false;
bool MultiGrid::fourth_order = false;
bool MultiGrid::volume_potential = false;
bool MultiGrid::direct_defect = false;
Real MultiGrid::h0 = 2.0 / (PNX - 2);

const MultiGrid::ifunc_t MultiGrid::halo_stages[] = {
    &MultiGrid::phi_real_boundary_begin_loop, &MultiGrid::phi_real_boundary_communicate,
    &MultiGrid::phi_real_boundary_wait, &MultiGrid::phi_real_boundary_end_loop,
    &MultiGrid::phi_amr_boundary_communicate, &MultiGrid::phi_amr_boundary_wait
};

const MultiGrid::ifunc_t MultiGrid::cycle_stages[] = {
    // Descend from fine blocks, correct interface fluxes, then smooth and restrict.
    &MultiGrid::vdown_init_recv, &MultiGrid::vdown_init_recv_wait, &MultiGrid::vdown_init_compute,
    &MultiGrid::vdown_init_adjust_recv, &MultiGrid::vdown_init_adjust_recv_wait,
    &MultiGrid::relax_begin_down_loop,
    &MultiGrid::relax_communicate, &MultiGrid::relax_wait, &MultiGrid::relax_compute,
    &MultiGrid::relax_end_down_loop,
    // Restrict the remaining defect with current post-sweep face values.
    &MultiGrid::relax_communicate, &MultiGrid::relax_wait,
    &MultiGrid::vdown_init_send, &MultiGrid::vdown_init_send_wait,
    &MultiGrid::vdown_init_adjust_send, &MultiGrid::vdown_init_adjust_send_wait,
    // Add the trilinear parent correction, then post-smooth.
    &MultiGrid::vup_init_recv, &MultiGrid::vup_init_recv_wait, &MultiGrid::relax_begin_up_loop,
    &MultiGrid::relax_communicate, &MultiGrid::relax_wait, &MultiGrid::relax_compute,
    &MultiGrid::relax_end_up_loop,
    &MultiGrid::phi_real_boundary_begin_loop, &MultiGrid::correction_parent_halo,
    &MultiGrid::phi_real_boundary_wait, &MultiGrid::phi_real_boundary_end_loop,
    &MultiGrid::vup_init_send, &MultiGrid::vup_init_send_wait,
    &MultiGrid::dphi_amr_boundary_communicate, &MultiGrid::dphi_amr_boundary_wait,
    &MultiGrid::retire_dphi, &MultiGrid::phi_children_recv, &MultiGrid::phi_children_recv_wait,
    &MultiGrid::phi_children_send, &MultiGrid::phi_children_send_wait,
    &MultiGrid::phi_real_boundary_begin_loop, &MultiGrid::phi_real_boundary_communicate,
    &MultiGrid::phi_real_boundary_wait, &MultiGrid::phi_real_boundary_end_loop,
    &MultiGrid::phi_amr_boundary_communicate, &MultiGrid::phi_amr_boundary_wait,
    &MultiGrid::forces_compute, &MultiGrid::forces_adjust_send, &MultiGrid::forces_adjust_send_wait,
    &MultiGrid::forces_adjust_recv, &MultiGrid::forces_adjust_recv_wait, &MultiGrid::residual_error_compute
};

void MultiGrid::fourth_residual(FourthOrderHalo& halo) {
    halo.exchange();
    if (volume_potential) {
        halo.volume_operator();
        if (direct_defect)
            return;
    } else
        for (int l = 0; l < get_local_node_cnt(); ++l) {
            auto& block = *static_cast<MultiGrid*>(get_local_node(l));
            if (const auto* field = block.wide()) {
                for (int axis = 0; axis < 3; ++axis)
                    for (int k = 1; k <= N + (axis == 2); ++k)
                        for (int j = 1; j <= N + (axis == 1); ++j)
                            for (int i = 1; i <= N + (axis == 0); ++i) {
                                const Real g = field->face_acceleration(axis, i, j, k, block.dx);
                                if (axis == 0)
                                    block.local->x_faces()(i, j, k) = g;
                                else if (axis == 1)
                                    block.local->y_faces()(i, j, k) = g;
                                else
                                    block.local->fz(i, j, k) = g;
                            }
            }
        }
    // Reflux the actual high-order face integrals before measuring the defect.
    const auto end = std::end(cycle_stages);
    static const auto begin = std::find(std::begin(cycle_stages), end, &MultiGrid::forces_adjust_send);
    run_program(get_local_node_ptr(), get_local_node_cnt(), begin, end - begin);
}

Real MultiGrid::vcycle(FourthOrderHalo* halo) {
    MPI_datatypes_init();
    if (halo) {
        // Apply the existing composite multigrid inverse to the fourth-order
        // defect. The convergence test uses the fourth-order operator itself.
        static const auto end = std::find(std::begin(cycle_stages), std::end(cycle_stages),
                                          &MultiGrid::phi_children_send_wait) +
                                1;
        // On a uniform physical mesh every high-order halo comes from a leaf.
        static const auto uniform_end =
            std::find(std::begin(cycle_stages), end, &MultiGrid::retire_dphi) + 1;
        const auto last = halo->uniform() ? uniform_end : end;
        run_program(get_local_node_ptr(), get_local_node_cnt(), cycle_stages, last - cycle_stages);
        fourth_residual(*halo);
    } else {
        run_program(get_local_node_ptr(), get_local_node_cnt(), cycle_stages, std::size(cycle_stages));
    }
    Real sum = 0;
    for (int i = 0; i < get_local_node_cnt(); ++i) {
        sum += static_cast<MultiGrid*>(get_local_node(i))->local->residual_sum;
    }
    MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_DOUBLE, MPI_SUM, mpi_comm());
    return sum;
}

void MultiGrid::exchange_potential() {
    MPI_datatypes_init();
    run_program(get_local_node_ptr(), get_local_node_cnt(), halo_stages, std::size(halo_stages));
}

bool MultiGrid::check_for_refine() {
    if (!OctNode::check_for_refine()) return false;
    get_root()->compute_distribution();
    return true;
}

void MultiGrid::prepare_blocks() {
    for (int i = 0; i < get_local_node_cnt(); ++i) {
        auto* block = static_cast<MultiGrid*>(get_local_node(i));
        block->allocate_arrays();
        block->phi_calc_amr_bounds();
    }
}

void MultiGrid::MPI_datatypes_init() {
    if (types_initialized) return;
    // Face interiors serve the seven-point stencil. Coarse blocks forward edges
    // and corners in x, y, z order for quadratic fine-ghost interpolation.
    for (int face = 0; face < 6; ++face) {
        const int axis = face / 2;
        const int inner = (face & 1) ? PNX - 2 : 1;
        const int ghost = (face & 1) ? PNX - 1 : 0;
        int lo[3] = {1, 1, 1}, hi[3] = {PNX - 2, PNX - 2, PNX - 2};
        auto face_type = [&](MPI_Datatype& type, int position) {
            lo[axis] = hi[axis] = position;
            Grid::mpi_datatype(&type, lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], MPI_DOUBLE);
        };
        face_type(MPI_send_bnd1_t[face], inner);
        face_type(MPI_recv_bnd1_t[face], ghost);
        for (int d = 0; d < axis; ++d) {
            lo[d] = 0;
            hi[d] = PNX - 1;
        }
        face_type(MPI_send_bnd2_t[face], inner);
        face_type(MPI_recv_bnd2_t[face], ghost);
    }
    constexpr int half = (PNX - 2) / 2;
    for (int ci = 0; ci < 8; ++ci) {
        const int x = 1 + (ci & 1) * half;
        const int y = 1 + ((ci >> 1) & 1) * half;
        const int z = 1 + ((ci >> 2) & 1) * half;
        Grid::mpi_datatype(MPI_comm_child_t + ci, x, x + half - 1,
            y, y + half - 1, z, z + half - 1, MPI_DOUBLE);
        // The RHS reuses the y-face allocation and has no lower ghost cells.
        InteriorField<N,N+1,N>::mpi_datatype(MPI_rhs_child_t + ci,
            x-1, x+half-2, y-1, y+half-2, z-1, z+half-2, MPI_DOUBLE);
        // Each child interpolates locally from its coarse octant plus one halo.
        Grid::mpi_datatype(MPI_prolong_child_t + ci, x - 1, x + half, y - 1, y + half,
            z - 1, z + half, MPI_DOUBLE);
    }
    types_initialized = true;
}

void MultiGrid::release_mpi_types() {
    if (!types_initialized) return;
    for (int face = 0; face < 6; ++face) {
        MPI_Type_free(MPI_send_bnd1_t + face);
        MPI_Type_free(MPI_recv_bnd1_t + face);
        MPI_Type_free(MPI_send_bnd2_t + face);
        MPI_Type_free(MPI_recv_bnd2_t + face);
    }
    for (auto& octant : MPI_comm_child_t) MPI_Type_free(&octant);
    for (auto& octant : MPI_rhs_child_t) MPI_Type_free(&octant);
    for (auto& octant : MPI_prolong_child_t) MPI_Type_free(&octant);
    types_initialized = false;
}

} // namespace octotiger::multigrid::detail

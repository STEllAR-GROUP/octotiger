// Adapted from dmarce1/AstroHydro_AMR_MPI, revision 447b14372420.
#include "multigrid.h"
#include "../tag.h"

#include <algorithm>
#include <cassert>
#include <cmath>

namespace octotiger::multigrid::detail {

MultiGrid::MultiGrid() : dx(h0) {}

void MultiGrid::init() {
    OctNode::init();
    dx = h0;
}

void MultiGrid::create_child(const ChildIndex& child) {
    OctNode::create_child(child);
    static_cast<MultiGrid*>(get_child(child))->dx = dx * 0.5;
}

void MultiGrid::allocate_arrays() {
    local.reset(new Workspace);
}

Real MultiGrid::xc(int i) const {
    return (Real(get_location()[0]) * (PNX - 2) + i - 0.5) * dx
        - 0.5 * (PNX - 2) * h0;
}

Real MultiGrid::yc(int i) const {
    return (Real(get_location()[1]) * (PNX - 2) + i - 0.5) * dx
        - 0.5 * (PNX - 2) * h0;
}

Real MultiGrid::zc(int i) const {
    return (Real(get_location()[2]) * (PNX - 2) + i - 0.5) * dx
        - 0.5 * (PNX - 2) * h0;
}

int MultiGrid::guard_proc(OctFace f) const {
    if (is_real_bound(f)) {
        return get_sibling(f)->proc();
    } else if (is_phys_bound(f)) {
        return proc();
    } else {
        if (((my_child_index().vec()[f / 2]) ^ (f % 2)) != 1) {
            return get_parent()->get_sibling(f)->proc();
        } else {
            return get_parent()->proc();
        }
    }
}

void MultiGrid::dphi_amr_boundary_communicate(int) {
    send_amr_faces(local->dphi, TAG_RELAX);
}

void MultiGrid::wait_amr_faces() {
    int ready;
    MPI_Testall(local->amr.size(), local->amr_request.data(), &ready, MPI_STATUSES_IGNORE);
    if (ready) {
        for (std::size_t i = 0; i < local->amr.size(); ++i) delete[] local->mpi_buffer[i];
        inc_instruction_pointer();
    }
}

void MultiGrid::dphi_amr_boundary_wait(int) { wait_amr_faces(); }
void MultiGrid::phi_amr_boundary_wait(int) { wait_amr_faces(); }

void MultiGrid::forces_compute(int) {
    auto& fx = local->x_faces();
    auto& fy = local->y_faces();
    // Only normal face values adjacent to an interior cell enter the solve.

    for (int k = 1; k < PNX - 1; ++k) {
        for (int j = 1; j < PNX - 1; ++j) {
            for (int i = 1; i < PNX - 1; ++i) {
                fx(i,j,k) = -(local->phi(i,j,k) - local->phi(i-1,j,k)) / dx;
                fy(i,j,k) = -(local->phi(i,j,k) - local->phi(i,j-1,k)) / dx;
                local->fz(i,j,k) = -(local->phi(i,j,k) - local->phi(i,j,k-1)) / dx;
            }
            fx(PNX-1,j,k) = -(local->phi(PNX-1,j,k) - local->phi(PNX-2,j,k)) / dx;
        }
        for (int i = 1; i < PNX - 1; ++i)
            fy(i,PNX-1,k) = -(local->phi(i,PNX-1,k) - local->phi(i,PNX-2,k)) / dx;
    }
    for (int j = 1; j < PNX - 1; ++j)
        for (int i = 1; i < PNX - 1; ++i)
            local->fz(i,j,PNX-1) = -(local->phi(i,j,PNX-1) - local->phi(i,j,PNX-2)) / dx;
    inc_instruction_pointer();
}

void MultiGrid::forces_adjust_send(int) {
    auto& fx = local->x_faces();
    auto& fy = local->y_faces();
    Real v;
    int i, cnt, tag, dir;
    for (int face = 0; face < 6; face++) {
        dir = face / 2;
        if (is_amr_bound(face)) {
            local->mpi_buffer[face] = allocate_numeric<Real>((PNX - 2) * (PNX - 2) / 4);
            i = 1 + (PNX - 2) * (face & 1);
            cnt = 0;
            for (int k = 1; k < PNX - 1; k += 2) {
                for (int j = 1; j < PNX - 1; j += 2) {
                    if (dir == 0) {
                        v = +fx(i, j + 0, k + 0);
                        v += fx(i, j + 0, k + 1);
                        v += fx(i, j + 1, k + 0);
                        v += fx(i, j + 1, k + 1);
                    } else if (dir == 1) {
                        v = +fy(j + 0, i, k + 0);
                        v += fy(j + 0, i, k + 1);
                        v += fy(j + 1, i, k + 0);
                        v += fy(j + 1, i, k + 1);
                    } else {
                        v = +local->fz(j + 0, k + 0, i);
                        v += local->fz(j + 0, k + 1, i);
                        v += local->fz(j + 1, k + 0, i);
                        v += local->fz(j + 1, k + 1, i);
                    }
                    v *= 0.25;
                    local->mpi_buffer[face][cnt] = v;
                    cnt++;
                }
            }
            assert(cnt == (PNX-2)*(PNX-2)/4);
            tag = tag_gen(TAG_FORCE, get_id(), face);
            MPI_Isend(local->mpi_buffer[face], cnt, MPI_DOUBLE, guard_proc(face), tag, mpi_comm(), local->send_request + face);
        } else {
            local->send_request[face] = MPI_REQUEST_NULL;
        }
    }
    inc_instruction_pointer();
}

void MultiGrid::forces_adjust_send_wait(int) {
    int flag;
    MPI_Testall(6, local->send_request, &flag, MPI_STATUSES_IGNORE);
    if (flag) {
        for (int i = 0; i < 6; i++) {
            if (is_amr_bound(i)) {
                delete[] local->mpi_buffer[i];
            }
        }
    }
    if (flag) {
        inc_instruction_pointer();
    }
}

void MultiGrid::forces_adjust_recv(int) {
    if (!local->amr.empty()) {
        int tag;
        for (std::size_t i = 0; i < local->amr.size(); i++) {
            const int sz = (PNX - 2) * (PNX - 2) / 4;
            local->mpi_buffer[i] = allocate_numeric<Real>(sz);
            tag = tag_gen(TAG_FORCE, local->amr[i].child_id, local->amr[i].face);
            MPI_Irecv(local->mpi_buffer[i], sz, MPI_DOUBLE, local->amr[i].child_rank, tag, mpi_comm(), &local->amr_request[i]);
        }
    }
    inc_instruction_pointer();
}

void MultiGrid::forces_adjust_recv_wait(int) {
    auto& fx = local->x_faces();
    auto& fy = local->y_faces();
    int flag;
    if (!local->amr.empty()) {
        MPI_Testall(local->amr.size(), local->amr_request.data(), &flag, MPI_STATUSES_IGNORE);
        if (flag) {
            int cnt, dir;
            int i;
            for (std::size_t ci = 0; ci < local->amr.size(); ci++) {
                dir = local->amr[ci].face / 2;
                cnt = 0;
                i = (local->amr[ci].lo[dir] + 1) / 2;
                if (dir == 0) {
                    for (int k = local->amr[ci].lo[2] / 2; k <= local->amr[ci].hi[2] / 2; k++) {
                        for (int j = local->amr[ci].lo[1] / 2; j <= local->amr[ci].hi[1] / 2; j++) {
                            fx(i, j, k) = local->mpi_buffer[ci][cnt];
                            ++cnt;
                        }
                    }
                } else if (dir == 1) {
                    for (int k = local->amr[ci].lo[2] / 2; k <= local->amr[ci].hi[2] / 2; k++) {
                        for (int j = local->amr[ci].lo[0] / 2; j <= local->amr[ci].hi[0] / 2; j++) {
                            fy(j, i, k) = local->mpi_buffer[ci][cnt];
                            ++cnt;
                        }
                    }
                } else {
                    for (int k = local->amr[ci].lo[1] / 2; k <= local->amr[ci].hi[1] / 2; k++) {
                        for (int j = local->amr[ci].lo[0] / 2; j <= local->amr[ci].hi[0] / 2; j++) {
                            local->fz(j, k, i) = local->mpi_buffer[ci][cnt];
                            ++cnt;
                        }
                    }
                }
                delete[] local->mpi_buffer[ci];
            }
        }
    } else {
        flag = true;
    }
    if (flag) {
        inc_instruction_pointer();
    }
}

void MultiGrid::phi_calc_amr_bounds() {
    local->amr.clear();
    for (int axis = 0; axis < 3; ++axis) {
        const int first = axis == 0 ? 1 : 0;
        const int second = axis == 2 ? 1 : 2;
        const int low_face = axis * 2;
        for (int q = 0; q < 4; ++q) {
            const int a = q & 1, b = q >> 1;
            const int low = (a << first) + (b << second);
            const int high = low | (1 << axis);
            const auto* low_child = get_child(low);
            const auto* high_child = get_child(high);
            auto add_interface = [&](const OctNode* fine, int fine_face, int plane) {
                if (!fine) return;
                AmrFace f;
                f.face = fine_face;
                f.child_rank = fine->proc();
                f.child_id = fine->get_id();
                f.lo[axis] = f.hi[axis] = plane;
                f.lo[first] = 2 + a * (PNX - 2);
                f.hi[first] = f.lo[first] + PNX - 3;
                f.lo[second] = 2 + b * (PNX - 2);
                f.hi[second] = f.lo[second] + PNX - 3;
                local->amr.push_back(f);
            };

            if (!low_child && get_sibling(low_face))
                add_interface(get_sibling(low_face)->get_child(high), low_face + 1, 2);
            if (!high_child)
                add_interface(low_child, low_face + 1, PNX);
            if (!low_child)
                add_interface(high_child, low_face, PNX - 1);
            if (!high_child && get_sibling(low_face + 1))
                add_interface(get_sibling(low_face + 1)->get_child(low), low_face, 2 * PNX - 3);
        }
    }
    local->amr_request.resize(local->amr.size());
    local->mpi_buffer.resize(std::max<std::size_t>(6, local->amr.size()));
}

void MultiGrid::phi_children_recv(int) {
    int tag;

    for (int i = 0; i < 8; i++) {
        const auto* child = get_child(i);
        if (child != nullptr) {
            tag = tag_gen(TAG_CHILD, get_id(), i);
            MPI_Irecv(local->phi.ptr(), 1, MPI_comm_child_t[i], child->proc(), tag, mpi_comm(), local->recv_request + i);
        } else {
            local->recv_request[i] = MPI_REQUEST_NULL;
        }
    }
    inc_instruction_pointer();
}

void MultiGrid::phi_children_recv_wait(int) {
    int rc;
    MPI_Testall(8, local->recv_request, &rc, MPI_STATUSES_IGNORE);
    if (rc) {
        inc_instruction_pointer();
    }
}

template<class Octet>
void MultiGrid::send_octets(int message, Octet const& value) {
    if (get_level() != 0) {
        constexpr int half = (PNX - 2) / 2;
        constexpr int count = half * half * half;
        local->mpi_buffer[0] = allocate_numeric<Real>(count);
        int next = 0;
        for (int k = 1; k < PNX - 1; k += 2)
            for (int j = 1; j < PNX - 1; j += 2)
                for (int i = 1; i < PNX - 1; i += 2)
                    local->mpi_buffer[0][next++] = value(i,j,k);
        int tag = tag_gen(message, get_parent()->get_id(), my_child_index());
        MPI_Isend(local->mpi_buffer[0], count, MPI_DOUBLE, get_parent()->proc(), tag,
            mpi_comm(), local->send_request);
    }
    inc_instruction_pointer();
}

void MultiGrid::wait_octets() {
    if (get_level() != 0) {
        int done;
        MPI_Test(local->send_request, &done, MPI_STATUS_IGNORE);
        if (!done) return;
        delete[] local->mpi_buffer[0];
    }
    inc_instruction_pointer();
}

void MultiGrid::phi_children_send(int) {
    send_octets(TAG_CHILD, [&](int i, int j, int k) {
        return fourth_order && !volume_potential
                   ? FourthOrderHalo::interpolate(*this, i + 0.5, j + 0.5, k + 0.5)
                   : local->phi.oct_avg(i, j, k);
    });
}

void MultiGrid::vdown_init_send(int) {
    // The normalized fine correction residual is b + D(e)/6, where D is the
    // undivided Laplacian. H=2h gives 4 times its eight-cell volume average.
    send_octets(TAG_VDOWN, [&](int i, int j, int k) {
        Real rhs = 0.0, laplacian = 0.0;
        for (int z = k; z < k + 2; ++z)
            for (int y = j; y < j + 2; ++y)
                for (int x = i; x < i + 2; ++x) {
                    rhs += local->correction_rhs(x,y,z);
                    laplacian += local->dphi.divergence(x,y,z);
                }
        return 0.5 * (rhs + laplacian / 6.0);
    });
}
void MultiGrid::phi_children_send_wait(int) { wait_octets(); }
void MultiGrid::vdown_init_send_wait(int) { wait_octets(); }

void MultiGrid::phi_amr_boundary_communicate(int) {
    send_amr_faces(local->phi, TAG_PHI);
}

void MultiGrid::send_amr_faces(Grid const& field, int message) {
    if (!local->amr.empty()) {
        int cnt, tag_send;
        for (std::size_t i = 0; i < local->amr.size(); i++) {
            int sz = (PNX - 2) * (PNX - 2);
            local->mpi_buffer[i] = allocate_numeric<Real>(sz);
            cnt = 0;
            for (int l = local->amr[i].lo[2]; l <= local->amr[i].hi[2]; l++) {
                for (int k = local->amr[i].lo[1]; k <= local->amr[i].hi[1]; k++) {
                    for (int j = local->amr[i].lo[0]; j <= local->amr[i].hi[0]; j++) {
                        local->mpi_buffer[i][cnt] = field.interp(j, k, l);
                        ++cnt;
                    }
                }
            }
            tag_send = tag_gen(message, local->amr[i].child_id, local->amr[i].face);
            MPI_Isend(local->mpi_buffer[i], cnt, MPI_DOUBLE, local->amr[i].child_rank, tag_send, mpi_comm(), &local->amr_request[i]);
        }
    }
    inc_instruction_pointer();
}

void MultiGrid::phi_real_boundary_communicate(int) { exchange_axis(local->phi, false); }
void MultiGrid::correction_parent_halo(int) { exchange_axis(local->dphi, true); }

void MultiGrid::exchange_axis(Grid& field, bool correction) {
    const int dir = local->cx;
    int tag_send, tag_recv;

    MPI_Datatype send_type, recv_type;
    for (int face = 2 * dir; face < 2 * dir + 2; face++) {
        const auto* sibling = get_sibling(face);
        tag_recv = tag_gen(TAG_PHI, get_id(), face);
        if (is_real_bound(face) && !(correction && get_level() == get_max_level())) {
            tag_send = tag_gen(TAG_PHI, sibling->get_id(), (face ^ 1));
            if (get_level() == OctNode::get_max_level()) {
                send_type = MPI_send_bnd1_t[face];
                recv_type = MPI_recv_bnd1_t[face];
            } else {
                send_type = MPI_send_bnd2_t[face];
                recv_type = MPI_recv_bnd2_t[face];
            }
            MPI_Isend(field.ptr(), 1, send_type, sibling->proc(), tag_send, mpi_comm(), local->send_request + face);
            MPI_Irecv(field.ptr(), 1, recv_type, guard_proc(face), tag_recv, mpi_comm(), local->recv_request + face);
        } else if (!correction && !is_phys_bound(face)) {
            MPI_Irecv(field.ptr(), 1, MPI_recv_bnd1_t[face], guard_proc(face), tag_recv, mpi_comm(), local->recv_request + face);
            local->send_request[face] = MPI_REQUEST_NULL;
        } else {
            local->send_request[face] = MPI_REQUEST_NULL;
            local->recv_request[face] = MPI_REQUEST_NULL;
        }
    }
    inc_instruction_pointer();
}

void MultiGrid::phi_real_boundary_wait(int) {
    const int dir = local->cx;
    bool rc;
    int flag_recv, flag_send;
    MPI_Testall(2, local->recv_request + 2 * dir, &flag_recv, MPI_STATUSES_IGNORE);
    MPI_Testall(2, local->send_request + 2 * dir, &flag_send, MPI_STATUSES_IGNORE);
    rc = flag_recv && flag_send;
    if (rc) {
        inc_instruction_pointer();
    }
}

void MultiGrid::phi_real_boundary_begin_loop(int) {
    local->cx = 0;
    inc_instruction_pointer();
    local->ax = get_instruction_pointer();
}

void MultiGrid::phi_real_boundary_end_loop(int) {
    local->cx++;
    if (local->cx < 3) {
        set_instruction_pointer(local->ax);
    } else {
        inc_instruction_pointer();
    }
}

void MultiGrid::relax_compute(int) {
    for (int k = 1; k < PNX - 1; k++) {
        for (int j = 1; j < PNX - 1; j++) {
            for (int i = (j + k) % 2 + 1; i < PNX - 1; i += 2) {
                local->dphi(i, j, k) += local->correction_rhs(i, j, k) + local->dphi.divergence(i, j, k) / 6.0;
            }
        }
    }
    for (int k = 1; k < PNX - 1; k++) {
        for (int j = 1; j < PNX - 1; j++) {
            for (int i = (j + k + 1) % 2 + 1; i < PNX - 1; i += 2) {
                local->dphi(i, j, k) += local->correction_rhs(i, j, k) + local->dphi.divergence(i, j, k) / 6.0;
            }
        }
    }
    inc_instruction_pointer();
}

void MultiGrid::relax_begin_down_loop(int) {
    local->cx = 1;
    inc_instruction_pointer();
    local->ax = get_instruction_pointer();
}

void MultiGrid::relax_end_down_loop(int) {
    local->cx++;
    if (local->cx <= 2) {
        set_instruction_pointer(local->ax);
    } else {
        inc_instruction_pointer();
    }
}
void MultiGrid::relax_begin_up_loop(int) {
    local->cx = 0;
    inc_instruction_pointer();
    local->ax = get_instruction_pointer();
}

void MultiGrid::relax_end_up_loop(int) {
    local->cx++;
    if (local->cx < 4) {
        set_instruction_pointer(local->ax);
    } else {
        inc_instruction_pointer();
    }
}

void MultiGrid::relax_communicate(int) {
    for (int face = 0; face < 6; ++face) {
        local->recv_request[face] = MPI_REQUEST_NULL;
        local->send_request[face] = MPI_REQUEST_NULL;
        if (auto* sibling = get_sibling(face)) {
            const int send_tag = tag_gen(TAG_RELAX, sibling->get_id(), face ^ 1, local->cx);
            const int recv_tag = tag_gen(TAG_RELAX, get_id(), face, local->cx);
            MPI_Isend(local->dphi.ptr(), 1, MPI_send_bnd1_t[face], sibling->proc(), send_tag,
                mpi_comm(), local->send_request + face);
            MPI_Irecv(local->dphi.ptr(), 1, MPI_recv_bnd1_t[face], sibling->proc(), recv_tag,
                mpi_comm(), local->recv_request + face);
        } else if (local->cx == 0 && is_amr_bound(face)) {
            // The coarser level is fixed during these post-sweeps.
            const int tag = tag_gen(TAG_RELAX, get_id(), face, 0);
            MPI_Irecv(local->dphi.ptr(), 1, MPI_recv_bnd1_t[face], guard_proc(face), tag,
                mpi_comm(), local->recv_request + face);
        }
    }
    inc_instruction_pointer();
}

void MultiGrid::relax_wait(int) {
    int received, sent;
    MPI_Testall(6, local->recv_request, &received, MPI_STATUSES_IGNORE);
    MPI_Testall(6, local->send_request, &sent, MPI_STATUSES_IGNORE);
    if (received && sent) inc_instruction_pointer();
}

void MultiGrid::residual_error_compute(int) {
    auto const& fx = local->x_faces();
    auto const& fy = local->y_faces();
    auto const& fz = local->fz;
    const Real inv_dx = 1 / dx;
    Real sum = 0;
    for_each_uncovered_cell([&](int i, int j, int k) {
        const Real divergence = ((fx(i, j, k) - fx(i+1, j, k))
            + (fy(i, j, k) - fy(i, j+1, k)) + (fz(i, j, k) - fz(i, j, k+1))) * inv_dx;
        const Real residual = divergence - local->S(i, j, k);
        sum += std::abs(residual);
        if (fourth_order)
            wide()->point(i, j, k) = residual;
    });
    local->residual_sum = sum * dx * dx * dx;
    inc_instruction_pointer();
}

void MultiGrid::vdown_init_recv(int) {
    // Each correction equation starts at zero, including physical and
    // descending AMR ghosts. Children deliver RHS data directly to covered cells.
    local->dphi = 0.0;
    int tag;
    for (int i = 0; i < 8; i++) {
        const auto* child = get_child(i);
        if (child != nullptr) {
            tag = tag_gen(TAG_VDOWN, get_id(), i);
            MPI_Irecv(local->correction_rhs.ptr(), 1, MPI_rhs_child_t[i], child->proc(), tag, mpi_comm(), local->recv_request + i);
        } else {
            local->recv_request[i] = MPI_REQUEST_NULL;
        }
    }
    inc_instruction_pointer();
}

void MultiGrid::vdown_init_recv_wait(int) {
    int flag;
    MPI_Testall(8, local->recv_request, &flag, MPI_STATUSES_IGNORE);
    if (flag) {
        inc_instruction_pointer();
    }
}

void MultiGrid::vdown_init_compute(int) {
    const Real dx2 = dx * dx;
    for_each_uncovered_cell([&](int i, int j, int k) {
        local->correction_rhs(i, j, k) =
            (fourth_order ? dx2 * (direct_defect ? local->fz(i, j, k) : wide()->point(i, j, k))
                          : local->phi.divergence(i, j, k) - dx2 * local->S(i, j, k)) *
            (1.0 / 6.0);
    });
    inc_instruction_pointer();
}

// Replace the coarse normal flux in the residual with the area-weighted fine flux.
void MultiGrid::vdown_init_adjust_send(int) {
    constexpr int count = N * N / 4;
    constexpr int stride[] = {1, PNX, PNX*PNX};
    for (int face = 0; face < 6; ++face) {
        if (!is_amr_bound(face)) {
            local->send_request[face] = MPI_REQUEST_NULL;
            continue;
        }
        const int axis = face / 2;
        const int normal = stride[axis];
        const int tangent1 = stride[axis == 0 ? 1 : 0], tangent2 = stride[axis == 2 ? 1 : 2];
        int first[3] = {1, 1, 1};
        first[axis] = N * (face & 1);
        const Real* phi = &local->phi(first[0], first[1], first[2]);
        const Real* e = &local->dphi(first[0], first[1], first[2]);
        auto jump = [&](int n) {
            return (fourth_order ? 0.0 : phi[n + normal] - phi[n]) + (e[n + normal] - e[n]);
        };
        // Send the physical and presmoothed correction fluxes in one packet.
        // Four fine gradients, area averaged and measured in coarse-cell widths.
        auto* packet = local->mpi_buffer[face] = allocate_numeric<Real>(count);
        int n = 0;
        for (int k = 0; k < N; k += 2)
            for (int j = 0; j < N; j += 2) {
                const int p = k*tangent2 + j*tangent1;
                packet[n++] = 0.5 * (jump(p) + jump(p+tangent1) +
                    jump(p+tangent2) + jump(p+tangent1+tangent2));
            }
        const int tag = tag_gen(TAG_DPHI, get_id(), face);
        MPI_Isend(packet, count, MPI_DOUBLE, guard_proc(face), tag, mpi_comm(), local->send_request + face);
    }
    inc_instruction_pointer();
}

void MultiGrid::vdown_init_adjust_send_wait(int) {
    int flag;
    MPI_Testall(6, local->send_request, &flag, MPI_STATUSES_IGNORE);
    if (flag) {
        for (int i = 0; i < 6; i++) {
            if (is_amr_bound(i)) {
                delete[] local->mpi_buffer[i];
            }
        }
        inc_instruction_pointer();
    }
}

void MultiGrid::vdown_init_adjust_recv(int) {
    if (!local->amr.empty()) {
        int tag;
        for (std::size_t i = 0; i < local->amr.size(); i++) {
            const int sz = (PNX - 2) * (PNX - 2) / 4;
            local->mpi_buffer[i] = allocate_numeric<Real>(sz);
            tag = tag_gen(TAG_DPHI, local->amr[i].child_id, local->amr[i].face);
            MPI_Irecv(local->mpi_buffer[i], sz, MPI_DOUBLE, local->amr[i].child_rank, tag, mpi_comm(), &local->amr_request[i]);
        }
    }
    inc_instruction_pointer();
}

void MultiGrid::vdown_init_adjust_recv_wait(int) {
    int ready;
    MPI_Testall(local->amr.size(), local->amr_request.data(), &ready, MPI_STATUSES_IGNORE);
    if (!ready) return;
    constexpr int stride[] = {1, PNX, PNX*PNX};
    for (std::size_t i = 0; i < local->amr.size(); ++i) {
        const auto& f = local->amr[i];
        const int axis = f.face / 2;
        const int a = axis == 0 ? 1 : 0, b = axis == 2 ? 1 : 2;
        // This face map belongs to the uncovered coarse octant. Orient both
        // jumps from its cell toward the fine neighbor.
        const int sign = (f.face & 1) ? -1 : 1;
        int c[3];
        c[axis] = f.lo[axis] / 2;
        const Real* fine_jump = local->mpi_buffer[i];
        for (c[b] = f.lo[b]/2; c[b] <= f.hi[b]/2; ++c[b]) {
            for (c[a] = f.lo[a]/2; c[a] <= f.hi[a]/2; ++c[a]) {
                const Real* phi = &local->phi(c[0], c[1], c[2]);
                const Real coarse_jump = fourth_order ? 0.0 : phi[sign * stride[axis]] - phi[0];
                local->correction_rhs(c[0], c[1], c[2]) += (sign * *fine_jump++ - coarse_jump) / 6.0;
            }
        }
        delete[] local->mpi_buffer[i];
    }
    inc_instruction_pointer();
}

void MultiGrid::retire_dphi(int) {
    if (proc() == MPI_rank()) {
        int i, j, k;
        for (k = 1; k < PNX - 1; k++) {
            for (j = 1; j < PNX - 1; j++) {
                for (i = 1; i < PNX - 1; i++) {
                    local->phi(i, j, k) += local->dphi(i, j, k);
                }
            }
        }
    }
    inc_instruction_pointer();
}

void MultiGrid::vup_init_recv(int) {
    if (get_level() != 0) {
        constexpr int width = N / 2 + 2;
        constexpr int count = width * width * width;
        local->mpi_buffer[0] = allocate_numeric<Real>(count);
        const int tag = tag_gen(TAG_COARSE, get_id(), my_child_index());
        MPI_Irecv(local->mpi_buffer[0], count, MPI_DOUBLE, get_parent()->proc(), tag,
            mpi_comm(), local->recv_request);
    }
    inc_instruction_pointer();
}

void MultiGrid::vup_init_recv_wait(int) {
    if (get_level() != 0) {
        int done;
        MPI_Test(local->recv_request, &done, MPI_STATUS_IGNORE);
        if (!done) return;
        // Fine centers lie 1/4 of a coarse spacing from their parent center.
        // Share each y-z interpolation between neighboring fine pairs along x.
        constexpr int width = N / 2 + 2;
        const Real* parent = local->mpi_buffer[0];
        for (int k = 0; k < N; ++k) {
            const int sz = (k % 2 ? 1 : -1) * width * width;
            for (int j = 0; j < N; ++j) {
                const int sy = (j % 2 ? 1 : -1) * width;
                const Real* row = parent + width * (1 + j / 2 + width * (1 + k / 2));
                auto yz = [&](int x) {
                    return (9 * row[x] + 3 * (row[x + sy] + row[x + sz]) + row[x + sy + sz]) / 64;
                };
                Real left = yz(0), middle = yz(1);
                for (int x = 1; x <= N / 2; ++x) {
                    const Real right = yz(x + 1);
                    local->dphi(2*x-1, j+1, k+1) += 3*middle + left;
                    local->dphi(2*x,   j+1, k+1) += 3*middle + right;
                    left = middle;
                    middle = right;
                }
            }
        }
        delete[] local->mpi_buffer[0];
    }
    inc_instruction_pointer();
}

void MultiGrid::vup_init_send(int) {

    int tag;
    for (int ci = 0; ci < 8; ci++) {
        const auto* child = get_child(ci);
        if (child == nullptr) {
            local->send_request[ci] = MPI_REQUEST_NULL;
        } else {
            tag = tag_gen(TAG_COARSE, child->get_id(), ci);
            MPI_Isend(local->dphi.ptr(), 1, MPI_prolong_child_t[ci], child->proc(), tag, mpi_comm(), local->send_request + ci);
        }
    }
    inc_instruction_pointer();
}

void MultiGrid::vup_init_send_wait(int) {
    int flag;
    MPI_Testall(8, local->send_request, &flag, MPI_STATUSES_IGNORE);
    if (flag) {
        inc_instruction_pointer();
    }

}

} // namespace octotiger::multigrid::detail

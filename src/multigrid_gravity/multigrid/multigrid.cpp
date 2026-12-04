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

bool MultiGrid::poisson_zone_is_refined(int i, int j, int k) const {
    const int octant = (2 * i / PNX) + 2 * (2 * j / PNX) + 4 * (2 * k / PNX);
    return get_child(octant) != nullptr;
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

// Coarse correction ghosts use injection. Potential ghosts use quadratic interpolation.
void MultiGrid::dphi_amr_boundary_communicate(int) {
    constexpr int count = N * N / 4;
    for (std::size_t i = 0; i < local->amr.size(); ++i) {
        auto const& f = local->amr[i];
        local->mpi_buffer[i] = allocate_numeric<Real>(count);
        int next = 0;
        // Each of these coarse corrections fills four fine face cells.
        for (int k = f.lo[2]; k <= f.hi[2]; k += 2)
            for (int j = f.lo[1]; j <= f.hi[1]; j += 2)
                for (int x = f.lo[0]; x <= f.hi[0]; x += 2)
                    local->mpi_buffer[i][next++] = local->dphi(x / 2, j / 2, k / 2);
        assert(next == count);
        int tag = tag_gen(TAG_RELAX, f.child_id, f.face, 0);
        MPI_Isend(local->mpi_buffer[i], count, MPI_DOUBLE, f.child_rank, tag,
            mpi_comm(), &local->amr_request[i]);
    }
    inc_instruction_pointer();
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

void MultiGrid::send_octet_averages(Grid const& field, int message) {
    if (get_level() != 0) {
        constexpr int half = (PNX - 2) / 2;
        constexpr int count = half * half * half;
        local->mpi_buffer[0] = allocate_numeric<Real>(count);
        int next = 0;
        for (int k = 1; k < PNX - 1; k += 2)
            for (int j = 1; j < PNX - 1; j += 2)
                for (int i = 1; i < PNX - 1; i += 2)
                    local->mpi_buffer[0][next++] = field.oct_avg(i,j,k);
        int tag = tag_gen(message, get_parent()->get_id(), my_child_index());
        MPI_Isend(local->mpi_buffer[0], count, MPI_DOUBLE, get_parent()->proc(), tag,
            mpi_comm(), local->send_request);
    }
    inc_instruction_pointer();
}

void MultiGrid::wait_octet_averages() {
    if (get_level() != 0) {
        int done;
        MPI_Test(local->send_request, &done, MPI_STATUS_IGNORE);
        if (!done) return;
        delete[] local->mpi_buffer[0];
    }
    inc_instruction_pointer();
}

void MultiGrid::phi_children_send(int) { send_octet_averages(local->phi, TAG_CHILD); }
void MultiGrid::vdown_init_send(int) { send_octet_averages(local->dphi, TAG_VDOWN); }
void MultiGrid::phi_children_send_wait(int) { wait_octet_averages(); }
void MultiGrid::vdown_init_send_wait(int) { wait_octet_averages(); }

void MultiGrid::phi_amr_boundary_communicate(int) {
    if (!local->amr.empty()) {
        int cnt, tag_send;
        for (std::size_t i = 0; i < local->amr.size(); i++) {
            int sz = (PNX - 2) * (PNX - 2);
            local->mpi_buffer[i] = allocate_numeric<Real>(sz);
            cnt = 0;
            for (int l = local->amr[i].lo[2]; l <= local->amr[i].hi[2]; l++) {
                for (int k = local->amr[i].lo[1]; k <= local->amr[i].hi[1]; k++) {
                    for (int j = local->amr[i].lo[0]; j <= local->amr[i].hi[0]; j++) {
                        local->mpi_buffer[i][cnt] = local->phi.interp(j, k, l);
                        ++cnt;
                    }
                }
            }
            tag_send = tag_gen(TAG_PHI, local->amr[i].child_id, local->amr[i].face);
            MPI_Isend(local->mpi_buffer[i], cnt, MPI_DOUBLE, local->amr[i].child_rank, tag_send, mpi_comm(), &local->amr_request[i]);
        }
    }
    inc_instruction_pointer();
}

void MultiGrid::phi_real_boundary_communicate(int) {
    const int dir = local->cx;
    int tag_send, tag_recv;

    MPI_Datatype send_type, recv_type;
    for (int face = 2 * dir; face < 2 * dir + 2; face++) {
        const auto* sibling = get_sibling(face);
        tag_recv = tag_gen(TAG_PHI, get_id(), face);
        if (is_real_bound(face)) {
            tag_send = tag_gen(TAG_PHI, sibling->get_id(), (face ^ 1));
            if (get_level() == OctNode::get_max_level()) {
                send_type = MPI_send_bnd1_t[face];
                recv_type = MPI_recv_bnd1_t[face];
            } else {
                send_type = MPI_send_bnd2_t[face];
                recv_type = MPI_recv_bnd2_t[face];
            }
            MPI_Isend(local->phi.ptr(), 1, send_type, sibling->proc(), tag_send, mpi_comm(), local->send_request + face);
            MPI_Irecv(local->phi.ptr(), 1, recv_type, guard_proc(face), tag_recv, mpi_comm(), local->recv_request + face);
        } else if (!is_phys_bound(face)) {
            MPI_Irecv(local->phi.ptr(), 1, MPI_recv_bnd1_t[face], guard_proc(face), tag_recv, mpi_comm(), local->recv_request + face);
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
                local->dphi(i, j, k) += local->dphi1(i, j, k) + local->dphi.divergence(i, j, k) / 6.0;
            }
        }
    }
    for (int k = 1; k < PNX - 1; k++) {
        for (int j = 1; j < PNX - 1; j++) {
            for (int i = (j + k + 1) % 2 + 1; i < PNX - 1; i += 2) {
                local->dphi(i, j, k) += local->dphi1(i, j, k) + local->dphi.divergence(i, j, k) / 6.0;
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
            constexpr int count = N * N / 4;
            local->mpi_buffer[face] = allocate_numeric<Real>(count);
            const int tag = tag_gen(TAG_RELAX, get_id(), face, 0);
            MPI_Irecv(local->mpi_buffer[face], count, MPI_DOUBLE, guard_proc(face), tag,
                mpi_comm(), local->recv_request + face);
        }
    }
    inc_instruction_pointer();
}

void MultiGrid::unpack_correction_face(int face) {
    const int axis = face / 2;
    const int ghost = (face & 1) ? PNX - 1 : 0;
    auto* first = &local->dphi(axis == 0 ? ghost : 1, axis == 1 ? ghost : 1, axis == 2 ? ghost : 1);
    const int stride1 = axis == 0 ? PNX : 1;
    const int stride2 = axis == 2 ? PNX : PNX * PNX;
    const Real* packed = local->mpi_buffer[face];
    for (int b = 0; b < N; b += 2) {
        for (int a = 0; a < N; a += 2) {
            const Real value = *packed++;
            Real* patch = first + a * stride1 + b * stride2;
            patch[0] = patch[stride1] = patch[stride2] = patch[stride1 + stride2] = value;
        }
    }
    delete[] local->mpi_buffer[face];
}

void MultiGrid::relax_wait(int) {
    int received, sent;
    MPI_Testall(6, local->recv_request, &received, MPI_STATUSES_IGNORE);
    MPI_Testall(6, local->send_request, &sent, MPI_STATUSES_IGNORE);
    if (received && sent) {
        if (local->cx == 0) {
            for (int face = 0; face < 6; ++face)
                if (is_amr_bound(face)) unpack_correction_face(face);
        }
        inc_instruction_pointer();
    }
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
        sum += std::abs(divergence - local->S(i, j, k));
    });
    local->residual_sum = sum * dx * dx * dx;
    inc_instruction_pointer();
}

void MultiGrid::vdown_init_recv(int) {
    int tag;

    for (int j = 1; j < PNX - 1; j++) {
        for (int k = 1; k < PNX - 1; k++) {
            local->dphi(0, j, k) = 0.0;
            local->dphi(j, 0, k) = 0.0;
            local->dphi(j, k, 0) = 0.0;
            local->dphi(PNX - 1, j, k) = 0.0;
            local->dphi(j, PNX - 1, k) = 0.0;
            local->dphi(j, k, PNX - 1) = 0.0;
        }
    }
    for (int i = 0; i < 8; i++) {
        const auto* child = get_child(i);
        if (child != nullptr) {
            tag = tag_gen(TAG_VDOWN, get_id(), i);
            MPI_Irecv(local->dphi.ptr(), 1, MPI_comm_child_t[i], child->proc(), tag, mpi_comm(), local->recv_request + i);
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
        local->dphi(i, j, k) =
            (local->phi.divergence(i, j, k) - dx2 * local->S(i, j, k)) * (1.0 / 6.0);
    });
    inc_instruction_pointer();
}

// Replace the coarse normal flux in the residual with the area-weighted fine flux.
void MultiGrid::vdown_init_adjust_send(int) {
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
                        v = +local->phi(i, j + 0, k + 0) - local->phi(i - 1, j + 0, k + 0);
                        v += local->phi(i, j + 1, k + 0) - local->phi(i - 1, j + 1, k + 0);
                        v += local->phi(i, j + 0, k + 1) - local->phi(i - 1, j + 0, k + 1);
                        v += local->phi(i, j + 1, k + 1) - local->phi(i - 1, j + 1, k + 1);
                    } else if (dir == 1) {
                        v = +local->phi(j + 0, i, k + 0) - local->phi(j + 0, i - 1, k + 0);
                        v += local->phi(j + 1, i, k + 0) - local->phi(j + 1, i - 1, k + 0);
                        v += local->phi(j + 0, i, k + 1) - local->phi(j + 0, i - 1, k + 1);
                        v += local->phi(j + 1, i, k + 1) - local->phi(j + 1, i - 1, k + 1);
                    } else {
                        v = +local->phi(j + 0, k + 0, i) - local->phi(j + 0, k + 0, i - 1);
                        v += local->phi(j + 1, k + 0, i) - local->phi(j + 1, k + 0, i - 1);
                        v += local->phi(j + 0, k + 1, i) - local->phi(j + 0, k + 1, i - 1);
                        v += local->phi(j + 1, k + 1, i) - local->phi(j + 1, k + 1, i - 1);
                    }
                    v *= 0.5;
                    local->mpi_buffer[face][cnt] = v;
                    cnt++;
                }
            }
            assert(cnt == (PNX-2)*(PNX-2)/4);
            tag = tag_gen(TAG_DPHI, get_id(), face);
            MPI_Isend(local->mpi_buffer[face], cnt, MPI_DOUBLE, guard_proc(face), tag, mpi_comm(), local->send_request + face);
        } else {
            local->send_request[face] = MPI_REQUEST_NULL;
        }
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
    int flag;
    if (!local->amr.empty()) {
        MPI_Testall(local->amr.size(), local->amr_request.data(), &flag, MPI_STATUSES_IGNORE);
        if (flag) {
            int cnt, dir;
            Real v, d;
            int i;
            for (std::size_t ci = 0; ci < local->amr.size(); ci++) {
                dir = local->amr[ci].face / 2;
                cnt = 0;
                i = (local->amr[ci].lo[dir] + 1) / 2;
                if (dir == 0) {
                    for (int k = local->amr[ci].lo[2] / 2; k <= local->amr[ci].hi[2] / 2; k++) {
                        for (int j = local->amr[ci].lo[1] / 2; j <= local->amr[ci].hi[1] / 2; j++) {
                            v = local->mpi_buffer[ci][cnt];
                            d = (local->phi(i, j, k) - local->phi(i - 1, j, k) - v) * (1.0 / 6.0);
                            if (!poisson_zone_is_refined(i, j, k)) {
                                local->dphi(i, j, k) += d;
                            }
                            if (!poisson_zone_is_refined(i - 1, j, k)) {
                                local->dphi(i - 1, j, k) -= d;
                            }
                            ++cnt;
                        }
                    }
                } else if (dir == 1) {
                    for (int k = local->amr[ci].lo[2] / 2; k <= local->amr[ci].hi[2] / 2; k++) {
                        for (int j = local->amr[ci].lo[0] / 2; j <= local->amr[ci].hi[0] / 2; j++) {
                            v = local->mpi_buffer[ci][cnt];
                            d = (local->phi(j, i, k) - local->phi(j, i - 1, k) - v) * (1.0 / 6.0);
                            if (!poisson_zone_is_refined(j, i, k)) {
                                local->dphi(j, i, k) += d;
                            }
                            if (!poisson_zone_is_refined(j, i - 1, k)) {
                                local->dphi(j, i - 1, k) -= d;
                            }
                            ++cnt;
                        }
                    }
                } else {
                    for (int k = local->amr[ci].lo[1] / 2; k <= local->amr[ci].hi[1] / 2; k++) {
                        for (int j = local->amr[ci].lo[0] / 2; j <= local->amr[ci].hi[0] / 2; j++) {
                            v = local->mpi_buffer[ci][cnt];
                            d = (local->phi(j, k, i) - local->phi(j, k, i - 1) - v) * (1.0 / 6.0);
                            if (!poisson_zone_is_refined(j, k, i)) {
                                local->dphi(j, k, i) += d;
                            }
                            if (!poisson_zone_is_refined(j, k, i - 1)) {
                                local->dphi(j, k, i - 1) -= d;
                            }
                            ++cnt;
                        }
                    }
                }
                delete[] local->mpi_buffer[ci];
            }
            inc_instruction_pointer();
        }
    } else {
        inc_instruction_pointer();
    }
}

void MultiGrid::vdown_init_store_dphi(int) {
    for (int k = 1; k < PNX - 1; k++) {
        for (int j = 1; j < PNX - 1; j++) {
            for (int i = 1; i < PNX - 1; i++) {
                local->dphi1(i, j, k) = local->dphi(i, j, k);
            }
        }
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
        constexpr int count = N * N * N / 8;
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
        // Preserve the variation within the octet while replacing its mean.
        const Real* parent = local->mpi_buffer[0];
        for (int k = 1; k < PNX - 1; k += 2) {
            for (int j = 1; j < PNX - 1; j += 2) {
                for (int i = 1; i < PNX - 1; i += 2) {
                    const Real change = *parent++ - local->dphi.oct_avg(i, j, k);
                    for (int z = k; z <= k + 1; ++z)
                        for (int y = j; y <= j + 1; ++y) {
                            local->dphi(i, y, z) += change;
                            local->dphi(i + 1, y, z) += change;
                        }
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
            MPI_Isend(local->dphi.ptr(), 1, MPI_comm_child_t[ci], child->proc(), tag, mpi_comm(), local->send_request + ci);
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

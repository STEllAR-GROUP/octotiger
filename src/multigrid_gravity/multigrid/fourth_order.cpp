#include "fourth_order.hpp"
#include "multigrid.h"
#include "../poisson/hanawa_boundary_plan.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace octotiger::multigrid::detail {
namespace {
constexpr int n = PNX - 2, width = n + 4;
constexpr std::array<int, 3> stride{1, width, width * width};

bool active(const MultiGrid& block) {
    for (int c = 0; c < 8; ++c)
        if (!block.get_child(c))
            return true;
    return false;
}

MultiGrid* covering_block(int level, const std::array<int, 3>& pos) {
    auto* node = MultiGrid::get_root();
    for (int bit = level - 1; bit >= 0; --bit) {
        auto* child =
            node->get_child(ChildIndex((pos[0] >> bit) & 1, (pos[1] >> bit) & 1, (pos[2] >> bit) & 1));
        if (!child)
            break;
        node = child;
    }
    return static_cast<MultiGrid*>(node);
}

// Interpolation is only needed across levels. Use the nearest consecutive
// nodes in this block, including point-restricted values in covered cells.
constexpr int taps = std::min(n, 6);
struct Weights {
    int first;
    std::array<double, taps> w;
    Weights(double x, double target_width) {
        first = std::clamp(int(std::floor(x)) - (taps / 2 - 1), 1, n - taps + 1);
        const double t = x - first;
        if (target_width > 0.) {
            // Interpolate the primitive on coarse faces, then difference it
            // across the fine cell. This reconstructs coarse volume averages.
            const double left = t + (1 - target_width) / 2, right = left + target_width;
            double sum = 0;
            for (int i = taps; i > 0; --i) {
                double a = 1., b = 1.;
                for (int j = 0; j <= taps; ++j)
                    if (j != i) {
                        a *= (left - j) / (i - j);
                        b *= (right - j) / (i - j);
                    }
                sum += (b - a) / target_width;
                w[i - 1] = sum;
            }
            return;
        }
        for (int i = 0; i < taps; ++i) {
            double value = 1;
            for (int j = 0; j < taps; ++j)
                if (i != j)
                    value *= (t - j) / (i - j);
            w[i] = value;
        }
    }
};
}

std::array<Real, 3> FourthField::acceleration(int i, int j, int k, Real dx) const {
    const auto* p = ptr() + (i + 1) + width * ((j + 1) + width * (k + 1));
    std::array<Real, 3> g;
    for (int d = 0; d < 3; ++d) {
        const int s = stride[d];
        g[d] = ((p[2 * s] - p[-2 * s]) - 8 * (p[s] - p[-s])) / (12 * dx);
    }
    return g;
}

Real FourthField::face_acceleration(int axis, int i, int j, int k, Real dx) const {
    // p is the cell on the positive side. Cubic normal differentiation
    // gives the point derivative at the face center. The transverse
    // Laplacian correction integrates that derivative over the square.
    const auto* p = ptr() + (i + 1) + width * ((j + 1) + width * (k + 1));
    const int s = stride[axis], a = stride[(axis + 1) % 3], b = stride[(axis + 2) % 3];
    auto jump = [&](int offset) { return p[offset] - p[offset - s]; };
    return ((p[s] - p[-2 * s]) - 23 * jump(0) - (jump(a) + jump(-a) + jump(b) + jump(-b))) / (24 * dx);
}

Real FourthOrderHalo::interpolate(const MultiGrid& block, Real x, Real y, Real z, Real target_width) {
    const Weights wx(x, target_width), wy(y, target_width), wz(z, target_width);
    double value = 0;
    for (int k = 0; k < taps; ++k) {
        double plane = 0;
        for (int j = 0; j < taps; ++j) {
            double row = 0;
            for (int i = 0; i < taps; ++i)
                row += wx.w[i] * block.get_phi(wx.first + i, wy.first + j, wz.first + k);
            plane += wy.w[j] * row;
        }
        value += wz.w[k] * plane;
    }
    return value;
}

int FourthOrderHalo::Patch::size() const {
    return (hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1) * (hi[2] - lo[2] + 1);
}

namespace {
int stage_index(int i, int j, int k) { return ((i + 2) * (n + 6) + j + 2) * (n + 6) + k + 2; }
}
void FourthOrderHalo::Patch::pack(Real* packet, bool stage) const {
    std::array<Real, n> scratch;
    const int shift = dest->get_level() - source->get_level();
    const int ratio = 1 << shift;
    std::array<int, 3> delta;
    for (int d = 0; d < 3; ++d)
        delta[d] = (dest->get_location()[d] - ratio * source->get_location()[d]) * n;
    for (int k = lo[2]; k <= hi[2]; ++k)
        for (int j = lo[1]; j <= hi[1]; ++j) {
            auto* out = packet ? packet : stage ? scratch.data() : &dest->wide()->point(lo[0], j, k);
            const int count = hi[0] - lo[0] + 1;
            if (!shift) {
                const auto& field = source->local->phi;
                const auto* row =
                    field.ptr() + (lo[0] + delta[0]) + PNX * ((j + delta[1]) + PNX * (k + delta[2]));
                std::copy_n(row, count, out);
            } else {
                const double y = 0.5 + (j + delta[1] - 0.5) / ratio;
                const double z = 0.5 + (k + delta[2] - 0.5) / ratio;
                for (int i = lo[0]; i <= hi[0]; ++i)
                    *out++ = interpolate(*source, 0.5 + (i + delta[0] - 0.5) / ratio, y, z,
                                         MultiGrid::volume_potential ? 1.0 / ratio : 0.);
            }
            if (packet)
                packet += count;
            else if (stage)
                for (int i = lo[0]; i <= hi[0]; ++i)
                    dest->local->stage[stage_index(i, j, k)] = scratch[i - lo[0]];
        }
}

void FourthOrderHalo::Patch::unpack(const Real* packet, bool stage) const {
    const int count = hi[0] - lo[0] + 1;
    for (int k = lo[2]; k <= hi[2]; ++k)
        for (int j = lo[1]; j <= hi[1]; ++j) {
            if (stage) {
                for (int i = lo[0]; i <= hi[0]; ++i)
                    dest->local->stage[stage_index(i, j, k)] = packet[i - lo[0]];
            } else
                std::copy_n(packet, count, &dest->wide()->point(lo[0], j, k));
            packet += count;
        }
}

void FourthOrderHalo::add_block(MultiGrid& dest) {
    const int rank = MPI_rank(), level = dest.get_level();
    if (active(dest)) {
        if (level < dest.get_max_level())
            uniform_ = false;
        if (dest.proc() == rank && !stage_)
            dest.local->wide = std::make_unique<FourthField>();
        const int reach = stage_ ? (3 + n - 1) / n : 1;
        for (int z = -reach; z <= reach; ++z)
            for (int y = -reach; y <= reach; ++y)
                for (int x = -reach; x <= reach; ++x) {
                    const std::array<int, 3> dir{x, y, z};
                    const int axes = (x != 0) + (y != 0) + (z != 0);
                    if (!axes || (!stage_ && (axes == 3 || (MultiGrid::volume_potential && axes > 1))))
                        continue;
                    std::array<int, 3> pos, lo, hi;
                    bool outside = false, empty = false;
                    for (int d = 0; d < 3; ++d) {
                        pos[d] = dest.get_location()[d] + dir[d];
                        outside |= pos[d] < 0 || pos[d] >= (1 << level);
                        const int depth = stage_ ? 3 : axes == 1 ? 2 : 1;
                        lo[d] = std::max(1 - depth, 1 + dir[d] * n);
                        hi[d] = std::min(n + depth, (dir[d] + 1) * n);
                        // Converged axial ghosts at depths 1 and 2 already
                        // reside on the receiver from the last residual.
                        if (stage_ && axes == 1 && dir[d] < 0)
                            hi[d] = std::min(hi[d], -2);
                        if (stage_ && axes == 1 && dir[d] > 0)
                            lo[d] = std::max(lo[d], n + 3);
                        empty |= lo[d] > hi[d];
                    }
                    if (empty)
                        continue;
                    if (outside) {
                        if (stage_ && dest.proc() == rank)
                            physical_.push_back({nullptr, &dest, lo, hi});
                        continue;
                    }
                    auto* src = covering_block(level, pos);
                    Patch patch{src, &dest, lo, hi};
                    if (src->proc() == rank && dest.proc() == rank)
                        local_.push_back(patch);
                    else if (src->proc() == rank)
                        peers_[dest.proc()].outgoing.push_back(patch);
                    else if (dest.proc() == rank)
                        peers_[src->proc()].incoming.push_back(patch);
                }
    }
    for (int i = 0; i < 8; ++i)
        if (auto* child = dest.get_child(i))
            add_block(*static_cast<MultiGrid*>(child));
}

FourthOrderHalo::FourthOrderHalo(bool stage, bool cuda) : stage_(stage) {
    add_block(*static_cast<MultiGrid*>(MultiGrid::get_root()));
    auto allocate = [](const std::vector<Patch>& patches, int& size) {
        for (const auto& p : patches) {
            if (size > std::numeric_limits<int>::max() - p.size())
                throw std::length_error("Fourth-order halo packet exceeds the MPI count range");
            size += p.size();
        }
        return std::unique_ptr<Real[]>(size ? allocate_numeric<Real>(size) : nullptr);
    };
    for (auto& entry : peers_) {
        auto& peer = entry.second;
        peer.send = allocate(peer.outgoing, peer.send_size);
        peer.recv = allocate(peer.incoming, peer.recv_size);
    }
    std::size_t wall_size = 0;
    for (const auto& p : physical_)
        wall_size += p.size();
    if (wall_size)
        wall_values_.reset(allocate_numeric<Real>(wall_size));
    requests_.reserve(2 * peers_.size());
    if (!stage_ && MultiGrid::volume_potential) {
        for (int l = 0; l < MultiGrid::get_local_node_cnt(); ++l) {
            auto& b = *static_cast<MultiGrid*>(MultiGrid::get_local_node(l));
            if (b.wide())
                volume_blocks_.push_back({b.wide()->ptr(), b.local->x_faces().ptr(),
                                          b.local->y_faces().ptr(), b.local->fz.ptr(), 1. / b.dx});
        }
        if (cuda) {
#ifdef OCTOTIGER_MG_CUDA
            MPI_Comm node;
            MPI_Comm_split_type(mpi_comm(), MPI_COMM_TYPE_SHARED, MPI_rank(), MPI_INFO_NULL, &node);
            int rank;
            MPI_Comm_rank(node, &rank);
            MPI_Comm_free(&node);
            int failed = 0;
            std::string error;
            try {
                if (!volume_blocks_.empty())
                    cuda_ = std::make_unique<HanawaCuda>(volume_blocks_.size(), !uniform_, rank);
            } catch (const std::exception& e) {
                failed = 1;
                error = e.what();
            }
            MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, mpi_comm());
            if (failed)
                throw std::runtime_error("Cannot initialize CUDA Poisson batch: " + error);
#else
            throw std::invalid_argument("Hanawa-Mullen CUDA requires OCTOTIGER_WITH_CUDA=ON");
#endif
        }
    }
}

void FourthOrderHalo::volume_operator() {
#ifdef OCTOTIGER_MG_CUDA
    if (cuda_) {
        try {
            if (cuda_error_.empty())
                cuda_->apply(volume_blocks_.data(), volume_blocks_.size());
        } catch (const std::exception& e) {
            cuda_error_ = e.what();
        }
        if (!cuda_error_.empty()) {
            // All ranks finish the outstanding reflux and residual collective.
            // Its nonfinite norm reports the device failure without an extra
            // all-reduce on every successful CUDA iteration.
            const Real invalid = std::numeric_limits<Real>::quiet_NaN();
            for (const auto& b : volume_blocks_) {
                if (!uniform_) {
                    std::fill_n(b.fx, PNX * PNX * PNX, invalid);
                    std::fill_n(b.fy, n * n * (n + 1), invalid);
                }
                std::fill_n(b.fz, uniform_ ? n * n * n : n * n * (n + 1), invalid);
            }
        }
    } else
#endif
#ifdef OCTOTIGER_MG_KOKKOS_SIMD
        hanawa_kokkos(volume_blocks_.data(), volume_blocks_.size(), !uniform_);
#else
        hanawa_cpu(volume_blocks_.data(), volume_blocks_.size(), !uniform_);
#endif
    if (uniform_) {
        for (int l = 0; l < MultiGrid::get_local_node_cnt(); ++l) {
            auto& b = *static_cast<MultiGrid*>(MultiGrid::get_local_node(l));
            Real sum = 0.;
            if (b.wide()) {
                Real* r = b.local->fz.ptr();
                const Real* source = b.local->S.ptr();
                for (int i = 0; i < n * n * n; ++i) {
                    r[i] -= source[i];
                    sum += std::abs(r[i]);
                }
            }
            b.local->residual_sum = sum * b.dx * b.dx * b.dx;
        }
    }
}

void FourthOrderHalo::restore_interiors() {
    for (int l = 0; l < MultiGrid::get_local_node_cnt(); ++l) {
        auto& block = *static_cast<MultiGrid*>(MultiGrid::get_local_node(l));
        if (auto* field = block.wide())
            for (int k = 1; k <= n; ++k)
                for (int j = 1; j <= n; ++j)
                    std::copy_n(&block.local->phi(1, j, k), n, &field->point(1, j, k));
    }
}

void HanawaBoundaryPlan::Builder::add_box(int level, const std::array<int, 3>& first,
        const std::array<int, 3>& size, Real* dest, const std::array<int, 3>& stride) {
    // Each incoming box stays within one block-aligned tile on every axis.
    // Assign edges and corners to their first exterior face, identically on
    // all recipients. This keeps the polynomial sweep tangent to that face.
    const int extent = n << level;
    int w = 0;
    while (w < 3 && first[w] >= 0 && first[w] < extent)
        ++w;
    assert(w < 3);
    const int u = (w + 1) % 3, v = (w + 2) % 3;
    for (int k = 0; k < size[w]; ++k)
        for (int j = 0; j < size[v]; ++j) {
            const std::array<int, 4> key{level, u, first[w] + k, first[v] + j};
            rows_[key].push_back({dest + k * stride[w] + j * stride[v],
                                  first[u], first[u] + size[u], stride[u]});
        }
}

HanawaBoundaryPlan HanawaBoundaryPlan::Builder::finish() {
    HanawaBoundaryPlan plan;
    std::size_t spans = 0;
    for (const auto& entry : rows_)
        spans += entry.second.size();
    plan.spans_.reserve(spans);
    plan.rows_.reserve(rows_.size());
    for (auto& [key, pieces] : rows_) {
        auto& planes = plan.planes_;
        if (planes.empty() || planes.back().level != key[0] || planes.back().axis != key[1] ||
            planes.back().w != key[2])
            planes.push_back({key[0], key[1], key[2], 0});
        std::sort(pieces.begin(), pieces.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });
        plan.spans_.insert(plan.spans_.end(), pieces.begin(), pieces.end());
        plan.rows_.push_back({key[3], plan.spans_.size()});
        planes.back().row_end = plan.rows_.size();
    }
    return plan;
}

HanawaBoundaryPlan FourthOrderHalo::isolated_boundary_plan(FourthOrderHalo* stage) {
    HanawaBoundaryPlan::Builder builder;
    auto add = [&](const MultiGrid& b, const std::array<int,3>& lo, const std::array<int,3>& size,
                   Real* out, const std::array<int,3>& strides) {
        std::array<int, 3> first;
        for (int d = 0; d < 3; ++d)
            first[d] = b.get_location()[d] * n + lo[d] - 1;
        builder.add_box(b.get_level(), first, size, out, strides);
    };
    // Two face layers feed the axial Poisson stencil. Stage exchange also
    // copies them from the converged wide field to hydro's transposed layout.
    for (int l = 0; l < MultiGrid::get_local_node_cnt(); ++l) {
        const auto& b = *static_cast<MultiGrid*>(MultiGrid::get_local_node(l));
        if (!b.wide())
            continue;
        for (int face = 0; face < 6; ++face) {
            if (!b.is_phys_bound(face))
                continue;
            const int axis = face / 2;
            std::array<int, 3> lo{1, 1, 1}, size{n, n, n};
            lo[axis] = (face & 1) ? n + 1 : -1;
            size[axis] = 2;
            add(b, lo, size, &b.wide()->point(lo[0], lo[1], lo[2]), stride);
        }
    }
    // The other stage ghosts stay private until a converged solve publishes
    // them. Build their spans against the existing x-contiguous wall cache.
    if (stage) {
        Real* out = stage->wall_values_.get();
        for (const auto& patch : stage->physical_) {
            std::array<int, 3> size;
            for (int d = 0; d < 3; ++d)
                size[d] = patch.hi[d] - patch.lo[d] + 1;
            add(*patch.dest, patch.lo, size, out, {1, size[0], size[0] * size[1]});
            out += patch.size();
        }
    }
    return builder.finish();
}

void FourthOrderHalo::cache_walls(const std::function<double(double, double, double)>& potential) {
    Real* out = wall_values_.get();
    for (const auto& p : physical_) {
        const auto& b = *p.dest;
        for (int k = p.lo[2]; k <= p.hi[2]; ++k)
            for (int j = p.lo[1]; j <= p.hi[1]; ++j)
                for (int i = p.lo[0]; i <= p.hi[0]; ++i)
                    *out++ = gravity_cube_average(potential, b.xc(i), b.yc(j), b.zc(k), b.get_dx());
    }
}

void FourthOrderHalo::exchange() {
    requests_.clear();
    for (auto& [rank, peer] : peers_)
        if (peer.recv_size)
            MPI_Irecv(peer.recv.get(), peer.recv_size, MPI_DOUBLE, rank, 0, mpi_comm(),
                      &requests_.emplace_back());
    for (auto& [rank, peer] : peers_)
        if (peer.send_size) {
            auto* out = peer.send.get();
            for (const auto& patch : peer.outgoing) {
                patch.pack(out, stage_);
                out += patch.size();
            }
            MPI_Isend(peer.send.get(), peer.send_size, MPI_DOUBLE, rank, 0, mpi_comm(),
                      &requests_.emplace_back());
        }
    if (!stage_)
        restore_interiors();
    else {
        for (int l = 0; l < MultiGrid::get_local_node_cnt(); ++l) {
            auto& b = *static_cast<MultiGrid*>(MultiGrid::get_local_node(l));
            if (!b.wide())
                continue;
            // Transpose from the x-contiguous solver to k-contiguous hydro.
            for (int i = -1; i <= n + 2; ++i)
                for (int j = -1; j <= n + 2; ++j)
                    for (int k = -1; k <= n + 2; ++k) {
                        if ((i < 1 || i > n) + (j < 1 || j > n) + (k < 1 || k > n) > 1)
                            continue;
                        b.local->stage[stage_index(i, j, k)] = b.wide()->point(i, j, k);
                    }
        }
        const Real* in = wall_values_.get();
        for (const auto& p : physical_) {
            p.unpack(in, true);
            in += p.size();
        }
    }
    for (const auto& patch : local_)
        patch.pack(nullptr, stage_);
    MPI_Waitall(requests_.size(), requests_.data(), MPI_STATUSES_IGNORE);
    for (auto& entry : peers_) {
        auto& peer = entry.second;
        const auto* in = peer.recv.get();
        for (const auto& patch : peer.incoming) {
            patch.unpack(in, stage_);
            in += patch.size();
        }
    }
}

} // namespace octotiger::multigrid::detail

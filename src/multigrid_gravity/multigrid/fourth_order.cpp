#include "fourth_order.hpp"
#include "multigrid.h"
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
    explicit Weights(double x) {
        first = std::clamp(int(std::floor(x)) - (taps / 2 - 1), 1, n - taps + 1);
        const double t = x - first;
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

Real FourthOrderHalo::interpolate(const MultiGrid& block, Real x, Real y, Real z) {
    const Weights wx(x), wy(y), wz(z);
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

void FourthOrderHalo::Patch::pack(Real* packet) const {
    const int shift = dest->get_level() - source->get_level();
    const int ratio = 1 << shift;
    std::array<int, 3> delta;
    for (int d = 0; d < 3; ++d)
        delta[d] = (dest->get_location()[d] - ratio * source->get_location()[d]) * n;
    for (int k = lo[2]; k <= hi[2]; ++k)
        for (int j = lo[1]; j <= hi[1]; ++j) {
            auto* out = packet ? packet : &dest->wide()->point(lo[0], j, k);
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
                    *out++ = interpolate(*source, 0.5 + (i + delta[0] - 0.5) / ratio, y, z);
            }
            if (packet)
                packet += count;
        }
}

void FourthOrderHalo::Patch::unpack(const Real* packet) const {
    const int count = hi[0] - lo[0] + 1;
    for (int k = lo[2]; k <= hi[2]; ++k)
        for (int j = lo[1]; j <= hi[1]; ++j) {
            std::copy_n(packet, count, &dest->wide()->point(lo[0], j, k));
            packet += count;
        }
}

void FourthOrderHalo::add_block(MultiGrid& dest) {
    const int rank = MPI_rank(), level = dest.get_level();
    if (active(dest)) {
        if (level < dest.get_max_level())
            uniform_ = false;
        if (dest.proc() == rank)
            dest.local->wide = std::make_unique<FourthField>();
        for (int z = -1; z <= 1; ++z)
            for (int y = -1; y <= 1; ++y)
                for (int x = -1; x <= 1; ++x) {
                    const std::array<int, 3> dir{x, y, z};
                    const int axes = std::abs(x) + std::abs(y) + std::abs(z);
                    if (axes == 0 || axes == 3)
                        continue;
                    std::array<int, 3> pos, lo, hi;
                    bool outside = false;
                    for (int d = 0; d < 3; ++d) {
                        pos[d] = dest.get_location()[d] + dir[d];
                        outside |= pos[d] < 0 || pos[d] >= (1 << level);
                        const int depth = axes == 1 ? 2 : 1;
                        lo[d] = dir[d] < 0 ? 1 - depth : dir[d] > 0 ? n + 1 : 1;
                        hi[d] = dir[d] < 0 ? 0 : dir[d] > 0 ? n + depth : n;
                    }
                    if (outside)
                        continue;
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

FourthOrderHalo::FourthOrderHalo() {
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
    requests_.reserve(2 * peers_.size());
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
                patch.pack(out);
                out += patch.size();
            }
            MPI_Isend(peer.send.get(), peer.send_size, MPI_DOUBLE, rank, 0, mpi_comm(),
                      &requests_.emplace_back());
        }
    restore_interiors();
    for (const auto& patch : local_)
        patch.pack(nullptr);
    MPI_Waitall(requests_.size(), requests_.data(), MPI_STATUSES_IGNORE);
    for (auto& entry : peers_) {
        auto& peer = entry.second;
        const auto* in = peer.recv.get();
        for (const auto& patch : peer.incoming) {
            patch.unpack(in);
            in += patch.size();
        }
    }
}

} // namespace octotiger::multigrid::detail

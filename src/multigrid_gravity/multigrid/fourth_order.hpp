// Fourth-order point-potential finite-volume gravity on a Cartesian octree.
#pragma once
#include "../array3d.h"
#include <array>
#include <map>
#include <vector>

namespace octotiger::multigrid::detail {
class MultiGrid;

// The extended potential uses the same one-based interior coordinates as Grid.
class FourthField : public Array3d<Real, PNX + 2, PNX + 2, PNX + 2> {
    using Base = Array3d<Real, PNX + 2, PNX + 2, PNX + 2>;

public:
    FourthField() : Base(true) {}
    Real& point(int i, int j, int k) { return Base::operator()(i + 1, j + 1, k + 1); }
    Real point(int i, int j, int k) const { return Base::operator()(i + 1, j + 1, k + 1); }
    std::array<Real, 3> acceleration(int i, int j, int k, Real dx) const;
    Real face_acceleration(int axis, int i, int j, int k, Real dx) const;
};

// Only adjacent owners exchange numeric data. The tree is already replicated,
// so both sides build the same ordered packet layout without exchanging indices.
class FourthOrderHalo {
    struct Patch {
        MultiGrid *source, *dest;
        std::array<int, 3> lo, hi;
        int size() const;
        void pack(Real* packet) const;
        void unpack(const Real* packet) const;
    };
    struct Peer {
        std::vector<Patch> outgoing, incoming;
        std::unique_ptr<Real[]> send, recv;
        int send_size = 0, recv_size = 0;
    };

    std::vector<Patch> local_;
    std::map<int, Peer> peers_;
    std::vector<MPI_Request> requests_;
    bool uniform_ = true;
    void add_block(MultiGrid&);

public:
    FourthOrderHalo();
    bool uniform() const { return uniform_; }
    void exchange();
    static void restore_interiors();
    static Real interpolate(const MultiGrid&, Real x, Real y, Real z);
};

} // namespace octotiger::multigrid::detail

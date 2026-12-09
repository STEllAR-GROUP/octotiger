// Fourth-order point-potential finite-volume gravity on a Cartesian octree.
#pragma once
#include "../array3d.h"
#include "hanawa_kernel.hpp"
#include <array>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace octotiger::multigrid::detail {
class MultiGrid;
class HanawaBoundaryPlan;

// Tensor Gauss mean of the spatial potential over a cube. The point scheme
// deconvolves harmonic multipole data; H&M uses the raw volume mean.
template <bool PointHarmonic = false, class Potential>
Real gravity_cube_average(const Potential& potential, Real x, Real y, Real z, Real h) {
    constexpr Real w[] = {5. / 18, 4. / 9, 5. / 18};
    const Real a = std::sqrt(3. / 5) * h / 2;
    Real mean = 0., outer = 0.;
    for (int k = -1; k <= 1; ++k)
        for (int j = -1; j <= 1; ++j)
            for (int i = -1; i <= 1; ++i) {
                const Real q = potential(x + i * a, y + j * a, z + k * a);
                mean += w[i + 1] * w[j + 1] * w[k + 1] * q;
                if constexpr (PointHarmonic)
                    if (i && j && k)
                        outer += q;
            }
    if constexpr (PointHarmonic)
        return mean + (5. / 22) * (mean - outer / 8);
    return mean;
}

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
        void pack(Real* packet, bool stage) const;
        void unpack(const Real* packet, bool stage) const;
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
    bool stage_;
    std::vector<Patch> physical_;
    std::unique_ptr<Real[]> wall_values_;
    std::vector<HanawaBlock> volume_blocks_;
    std::string cuda_error_;
#ifdef OCTOTIGER_MG_CUDA
    std::unique_ptr<HanawaCuda> cuda_;
#endif
    void add_block(MultiGrid&);

public:
    explicit FourthOrderHalo(bool stage = false, bool cuda = false);
    void volume_operator();
    const std::string& cuda_error() const { return cuda_error_; }
    bool uniform() const { return uniform_; }
    void exchange();
    static void restore_interiors();
    static Real interpolate(const MultiGrid&, Real x, Real y, Real z, Real target_width = 0.);
    static HanawaBoundaryPlan isolated_boundary_plan(FourthOrderHalo* stage);
    void cache_walls(const std::function<double(double, double, double)>& potential);
};

} // namespace octotiger::multigrid::detail

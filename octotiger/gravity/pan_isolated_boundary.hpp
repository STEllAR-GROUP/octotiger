// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include <mpi.h>
#include <array>
#include <memory>
#include <vector>

namespace octotiger::pan_dg {
// Isolated multipole data from the complete modal source of Δφ = source.
// All positions are scaled by the box width. Only harmonic moments are
// communicated. Face values are projected into the P3 tangential basis.
class isolated_dg_boundary {
public:
    isolated_dg_boundary(MPI_Comm, int degree, int level, int n, double dx,
        const std::vector<std::array<int,3>>& locations, const std::vector<int>& levels = {});
    ~isolated_dg_boundary();
    // False when the entire distributed source vanishes in every mode.
    bool project(const std::vector<const double*>& source, const std::vector<std::array<double*,6>>& faces);
private:
    struct data;
    std::unique_ptr<data> data_;
};
}

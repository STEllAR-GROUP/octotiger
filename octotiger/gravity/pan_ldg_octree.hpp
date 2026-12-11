// Distributed under the Boost Software License, Version 1.0.
#pragma once
#include "octotiger/gravity/pan_exchange.hpp"
#include "octotiger/gravity/pan_ldg_operator.hpp"

namespace octotiger::pan_dg {
class octree_ldg {
public:
    octree_ldg(MPI_Comm,pan_exchange&,int n,double dx,
        const std::vector<std::array<int,3>>& locations,int level,
        const std::vector<multigrid::mesh_block>& blocks,bool cuda=false,const std::vector<int>& levels = {});
    ~octree_ldg();
    // Delta phi = rhs in all twenty modes. phi enters as an initial guess.
    // Arrays are in native node order. Non-leaf pointers can be null.
    void solve(const std::vector<const double*>& rhs,const std::vector<double*>& phi,
        const std::vector<double*>& g,const std::vector<std::array<const double*,6>>& boundary);
private:
    struct implementation;
    std::unique_ptr<implementation> impl_;
};
}

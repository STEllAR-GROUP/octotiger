// Distributed under the Boost Software License, Version 1.0.
#pragma once

namespace octotiger::multigrid {

struct solve_result {
    int cycles;
    // Integral of |Laplacian(phi) - 4*pi*G*rho| over the composite mesh.
    double residual;
    bool converged;

    template <class Archive>
    void serialize(Archive& ar, unsigned) {
        ar & cycles & residual & converged;
    }
};

} // namespace octotiger::multigrid

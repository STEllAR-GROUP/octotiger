// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include <algorithm>

namespace unitiger_reconstruction {

inline double wall_momentum(double before,double wall,int sign,bool reflect,bool inflow) {
    return reflect ? 2*wall-before : inflow ? before :
        sign<0 ? std::min(before,wall) : std::max(before,wall);
}

inline double wall_energy(double energy,double rho,double before,double after) {
    return rho>0.0 && after!=before ? energy+0.5*(after-before)*(after+before)/rho : energy;
}

} // namespace unitiger_reconstruction

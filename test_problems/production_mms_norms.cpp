// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/test_problems/amr/mms_norms.hpp"

#include <stdexcept>

int main() {
    amr_mms::norm_region fine,coarse;
    std::array<double,6> e{},ref{};
    e[1]=3.0; ref[1]=2.0;
    fine.add(e,ref,0.25);
    e[1]=1.0; ref[1]=4.0;
    fine.add(e,ref,0.25);
    e[1]=4.0; ref[1]=8.0;
    coarse.add(e,ref,1.0);

    auto strip=fine;
    strip.merge(coarse,0.5);
    const auto error=strip.error[1].norms(strip.volume);
    const auto reference=strip.reference[1].norms(strip.volume);
    // Coarse cells span twice the strip thickness on that side.
    if (strip.cells!=3 || strip.volume!=1 || error[0]!=3 || error[1]!=std::sqrt(10.5) ||
        error[2]!=4 || reference[0]!=5.5 || reference[1]!=std::sqrt(37.0) || reference[2]!=8)
        throw std::runtime_error("Incorrect volume-weighted interface-strip norm");
    const auto fine_rms=fine.error[1].norms(fine.volume)[1];
    if (fine_rms!=std::sqrt(5.0) || strip.error[0].linf!=0.0)
        throw std::runtime_error("Incorrect separate region normalization or field indexing");
}

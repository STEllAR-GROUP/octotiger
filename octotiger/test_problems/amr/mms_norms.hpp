// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

class analytic_t;

namespace amr_mms {

// L1 integral, squared L2 integral, and maximum of unsigned magnitudes.
struct norm_moments {
    double l1=0.0, squared_l2=0.0, linf=0.0;

    void add(double magnitude,double volume) {
        l1+=volume*magnitude;
        squared_l2+=volume*magnitude*magnitude;
        linf=std::max(linf,magnitude);
    }
    void merge(const norm_moments& other,double volume_fraction=1.0) {
        l1+=volume_fraction*other.l1;
        squared_l2+=volume_fraction*other.squared_l2;
        linf=std::max(linf,other.linf);
    }
    std::array<double,3> norms(double volume) const {
        return {l1/volume,std::sqrt(squared_l2/volume),linf};
    }
    template<class Archive> void serialize(Archive& ar,unsigned) { ar & l1 & squared_l2 & linf; }
};

struct norm_region {
    // Quantities are rho, vector momentum, its three components, and gas energy.
    std::array<norm_moments,6> error, reference;
    std::uint64_t cells=0;
    double volume=0.0;

    void add(const std::array<double,6>& differences,const std::array<double,6>& exact,double dv) {
        ++cells;
        volume+=dv;
        for (unsigned i=0;i<error.size();++i) {
            error[i].add(differences[i],dv);
            reference[i].add(exact[i],dv);
        }
    }
    void merge(const norm_region& other,double volume_fraction=1.0) {
        cells+=other.cells;
        volume+=volume_fraction*other.volume;
        for (unsigned i=0;i<error.size();++i) {
            error[i].merge(other.error[i],volume_fraction);
            reference[i].merge(other.reference[i],volume_fraction);
        }
    }
    template<class Archive> void serialize(Archive& ar,unsigned) { ar & error & reference & cells & volume; }
};

analytic_t compare_hierarchy(double time,long long steps);
} // namespace amr_mms

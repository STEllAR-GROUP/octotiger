// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/config/export_definitions.hpp"
#include "octotiger/unitiger/field_storage.hpp"
#include <array>
#include <memory>

namespace unitiger_mms { class profile; }
namespace amr_mms {
enum class quantity { state, forcing };

// One immutable FFT evaluation at cell centers on [-1/2,1/2]^3.
// Exact boundary values use the periodic spatial extension of the state.
class OCTOTIGER_EXPORT snapshot {
public:
    snapshot(int n, double t, quantity which, unitiger_mms::profile& profile);
    int index(double x,double y,double z) const;
    void copy(hydro::state_type& u,int cell,double x,double y,double z) const {
        const int src=index(x,y,z);
        for (std::size_t f=0; f<u.size(); ++f) u[f][cell]=field(f)[src];
    }
    const double* field(int f) const { return data_.data()+std::size_t(f)*size_; }
    const double time;
private:
    int n_, mask_;
    std::size_t size_;
    hydro::field_type data_;
};
OCTOTIGER_EXPORT std::shared_ptr<const snapshot> sample(double dx,double time,
    quantity which=quantity::state);
} // namespace amr_mms

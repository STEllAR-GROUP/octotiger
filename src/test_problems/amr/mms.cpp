// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/test_problems/amr/mms.hpp"
#include "octotiger/unitiger/mms_profile.hpp"
#include "octotiger/physcon.hpp"

#include <cmath>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>

namespace amr_mms {
namespace {
constexpr int fields = 15;
unitiger_mms::eos_parameters selected_eos() {
    unitiger_mms::eos_parameters eos;
    if (opts().eos==WD) {
        eos.kind=unitiger_mms::material::wd;
        eos.cold_a=physcon().A;
        eos.cold_b=physcon().B;
    } else if (opts().eos==IPR) {
        eos.kind=unitiger_mms::material::ipr;
        eos.gas_constant=physcon().kb/physcon().mh;
        eos.radiation_constant=4.0*physcon().sigma/physcon().c;
        for (std::size_t s=0; s<eos.inverse_mu.size(); ++s)
            eos.inverse_mu[s]=(opts().atomic_number.at(s)+1.0)/opts().atomic_mass.at(s);
    }
    return eos;
}

struct level {
    explicit level(int n) : profile(n,unitiger_riemann::solver::hllc,unitiger_riemann::energy_flux::gas_only,selected_eos()) {}
    unitiger_mms::profile profile;
    std::mutex mutex;
    std::array<std::shared_ptr<const snapshot>,2> last;
};

level& get_level(int n) {
    // FFTW plan construction is not thread-safe. Serialize plan creation
    // across levels; evaluations of already constructed levels are independent.
    static std::mutex mutex;
    static std::map<int,std::unique_ptr<level>> levels;
    std::lock_guard<std::mutex> lock(mutex);
    auto& data=levels[n];
    if (!data) data=std::make_unique<level>(n);
    return *data;
}
}

snapshot::snapshot(int n,double t,quantity which,unitiger_mms::profile& profile)
    : time(t), n_(n), mask_((n & (n-1)) ? -1 : n-1), size_(std::size_t(n)*n*n), data_(fields*size_) {
    for (int f=0;f<fields;++f) {
        double* dst=data_.data()+std::size_t(f)*size_;
        if (which==quantity::state) profile.state(t,f,dst);
        else profile.source(t,f,dst);
    }
}

int snapshot::index(double x,double y,double z) const {
    const auto coord=[this](double x) {
        const int i=int(std::floor((x+0.5)*n_));
        if (mask_>=0) return i & mask_;
        if (i>=0 && i<n_) return i;
        const int rem=i%n_;
        return rem<0 ? rem+n_ : rem;
    };
    return (coord(x)*n_+coord(y))*n_+coord(z);
}

std::shared_ptr<const snapshot> sample(double dx,double time,quantity which) {
    const double grid_width=1.0/dx;
    if (!(grid_width>=2.0 && grid_width*grid_width*grid_width<=std::numeric_limits<int>::max()))
        throw std::invalid_argument("AMR MMS grid size is outside the FFT index range");
    const int n=int(std::llround(grid_width));
    if (std::abs(n*dx-1.0)>8*std::numeric_limits<double>::epsilon())
        throw std::invalid_argument("AMR MMS requires cells that tile the unit box");
    // Boundary and diagnostic loops can ask for many individual cells. An
    // OS-thread cache avoids taking a shared lock per cell and never pins an
    // old RK stage after its callers have released it.
    struct entry { int n=0; double time=0; std::weak_ptr<const snapshot> value; };
    static thread_local std::array<entry,2> recent;
    auto& hit=recent[static_cast<unsigned>(which)];
    if (hit.n==n && hit.time==time)
        if (auto p=hit.value.lock()) return p;
    auto& data=get_level(n);
    std::lock_guard<std::mutex> lock(data.mutex);
    auto& last=data.last[static_cast<unsigned>(which)];
    if (!last || last->time!=time) {
        last.reset();
        last=std::make_shared<snapshot>(n,time,which,data.profile);
    }
    hit={n,time,last};
    return last;
}
} // namespace amr_mms

// Distributed under the Boost Software License, Version 1.0.
// Planar reduction of a periodic 3D contact on two spatial refinement levels.
// Every slab is homogeneous in y and z. Its four point fluxes and the four
// tangential fine-face averages are equal, so each is evaluated once.
#include "octotiger/unitiger/unitiger.hpp"
#include "octotiger/unitiger/hydro.hpp"
#include "octotiger/unitiger/physics_impl.hpp"
#include "octotiger/unitiger/weno_prolongation.hpp"

#include <cmath>
#include <cstdio>

namespace {
using phys = physics<3>;
using unitiger_reconstruction::scheme;
constexpr int nf = phys::spc_i+1;
const double entropy = std::pow(2.5,1.0/1.4);
constexpr double pi = 3.14159265358979323846;

double average(double x, double h, double xshift) {
    return 1+0.1*std::sin(2*pi*(x-xshift))*std::sin(pi*h)/(pi*h);
}

struct slab_state {
    const std::vector<double>& density;
    double velocity;
    struct field {
        const slab_state& u;
        int f;
        double operator[](int i) const {
            const double rho=u.density[i];
            switch (f) {
            case phys::rho_i: case phys::spc_i: return rho;
            case phys::egas_i: return 2.5+0.5*u.velocity*u.velocity*rho;
            case phys::tau_i: return entropy;
            case phys::sx_i: return u.velocity*rho;
            default: return 0;
            }
        }
    };
    field operator[](int f) const { return {*this,f}; }
    int size() const {return nf;}
};

struct states {
    std::vector<double> left, right;
    states(): left(nf),right(nf) {}
};

std::vector<double> fluxes(const slab_state& u, int n, double h) {
    states previous,cur;
    std::vector<double> flux(n+1),point_flux(nf);
    for (int i=-1;i<=n;++i) {
        unitiger_weno::reconstruct_cell4<3,phys>(u,3+i,{1,0,0},h,
            [&](int axis,int side,int q,int f,double x){
                if (axis==0 && q==0) (side?cur.right:cur.left)[f]=x;
            });
        if (i>=0) {
            double left_speed,right_speed;
            const std::array<double,3> point{i*h,0,0},frame{0,0,0};
            unitiger_riemann::hllc_point<3,phys>(previous.right,cur.left,0,point,frame,
                point_flux,left_speed,right_speed,nullptr,unitiger_riemann::energy_flux::gas_only);
            flux[i]=point_flux[phys::rho_i];
        }
        std::swap(previous,cur);
    }
    return flux;
}

struct evolution {
    std::vector<double> u;
    double global_error,interface_error,conservation_error;
};

evolution evolve(int n, int steps, double speed) {
    const double h=1.0/n, hf=0.5*h, dt=1.0/steps;
    const int nc=n/2;
    std::vector<double> u(nc+n), coarse(n+6),fine(n+6);
    const auto cell_size=[&](int i){return i<nc?h:hf;};
    const auto x=[&](int i){return i<nc?(i+0.5)*h:0.5+(i-nc+0.5)*hf;};
    for (int i=0;i<nc+n;++i) u[i]=average(x(i),cell_size(i),0);
    double worst=0;
    const auto mass=[&](){double m=0; for(int i=0;i<nc+n;++i)m+=u[i]*cell_size(i); return m;};
    const double initial_mass=mass();
    for (int step=0;step<steps;++step) {
        auto base=u;
        for (int rk=0;rk<10;++rk) {
            const auto coeff=unitiger_time::coefficients(unitiger_time::integrator::rk4,rk);
            // The fine half of the root mesh is restricted at this stage.
            for (int i=0;i<nc;++i) {
                coarse[3+i]=u[i];
                coarse[3+nc+i]=0.5*(u[nc+2*i]+u[nc+2*i+1]);
            }
            for (int k=0;k<3;++k) { coarse[k]=coarse[n+k]; coarse[n+3+k]=coarse[3+k]; }
            const slab_state parent{coarse,speed};
            const auto cf=fluxes(parent,n,h);
            std::copy(u.begin()+nc,u.end(),fine.begin()+3);
            for (int ghost=-3;ghost<n+3;) {
                if (ghost==0) ghost=n;
                const int global=(n+ghost+2*n)%(2*n), p=global/2;
                std::array<double,8*nf> family;
                unitiger_reconstruction::prolong_family(scheme::weno4,parent,p+3,{1,0,0},h,
                    {(p+0.5)*h,0,0},family.data());
                do {
                    const int child=(n+ghost+2*n)%(2*n);
                    if (child/2!=p) break;
                    fine[3+ghost]=family[child%2];
                    ++ghost;
                } while(ghost!=0 && ghost<n+3);
            }
            const auto ff=fluxes({fine,speed},n,hf);
            for (int i=0;i<nc+n;++i) {
                const int k=i-nc;
                // Fine flux at either refinement interface replaces the
                // coarse flux before the RK combination on either side.
                const double left=i<nc?(i==0?ff.back():cf[i]):ff[k];
                const double right=i<nc?(i+1==nc?ff.front():cf[i+1]):ff[k+1];
                u[i]=coeff.update(base[i],u[i]+coeff.step_fraction*dt*(left-right)/cell_size(i));
            }
            worst=std::max(worst,std::abs(mass()-initial_mass));
        }
    }
    double global=0,strip=0,strip_measure=0;
    for (int i=0;i<nc+n;++i) {
        const double err=std::abs(u[i]-average(x(i),cell_size(i),speed));
        global+=cell_size(i)*err;
        if(std::min({x(i),std::abs(x(i)-0.5),1-x(i)})<2*h) {
            strip+=cell_size(i)*err; strip_measure+=cell_size(i);
        }
    }
    return {std::move(u),global,strip/strip_measure,worst};
}
} // namespace

int main() {
    phys::set_n_species(1); phys::update_n_field();
    phys::set_fgamma(1.4); phys::set_dual_energy_switches(1e-3,1e-2);
    for (double speed : {-0.35,0.35}) {
        double prev=0,prev_strip=0,rate=0,strip_rate=0;
        for (int n : {16,32,64}) {
            auto q=evolve(n,64,speed);
            if (prev) {rate=std::log2(prev/q.global_error);strip_rate=std::log2(prev_strip/q.interface_error);}
            std::printf("spatial v=%g coarse=%d dt=1/64 L1=%.10g strip=%.10g orders=%.4f/%.4f stage_mass=%.3g\n",
                speed,n,q.global_error,q.interface_error,rate,strip_rate,q.conservation_error);
            if (!(q.conservation_error<2e-13)) return 1;
            prev=q.global_error;prev_strip=q.interface_error;
        }
        if (!(rate>3.7 && strip_rate>3.5)) return 1;
        const auto reference=evolve(16,96,speed);
        prev=0;
        for (int steps : {6,12,24}) {
            const auto q=evolve(16,steps,speed);
            double diff=0;
            for (int i=0;i<24;++i) diff+=(i<8?1.0/16:1.0/32)*std::abs(reference.u[i]-q.u[i]);
            if(prev) rate=std::log2(prev/diff);
            std::printf("temporal v=%g coarse=16 dt=1/%d L1(dt vs 1/96)=%.10g order=%.4f\n",
                speed,steps,diff,prev?rate:0);
            prev=diff;
        }
        if (!(rate>3.5)) return 1;
    }
}

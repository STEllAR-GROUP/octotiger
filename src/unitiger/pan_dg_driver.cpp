// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/pan_dg.hpp"
#include "octotiger/unitiger/pan_dg_oe.hpp"
#include "octotiger/unitiger/pan_dg_wave.hpp"
#ifdef OCTOTIGER_HAVE_CUDA
#include "octotiger/unitiger/pan_dg_cuda.hpp"
#endif
#include <array>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>

namespace octotiger::pan_dg {
namespace {
struct settings {
    int n = 16, steps = 0, threads = 1;
    double time = 0.02, gamma = 5.0/3.0;
    bool cuda = false, analytic = false, sod = false, oe = false;
};

int integer(std::string_view s) {
    int i;
    const auto end = s.data()+s.size();
    const auto r = std::from_chars(s.data(),end,i);
    if (r.ec != std::errc{} || r.ptr != end || i < 1)
        throw std::invalid_argument("expected a positive integer");
    return i;
}

double number(std::string_view s) {
    std::size_t end;
    const double v = std::stod(std::string(s),&end);
    if (end != s.size() || !std::isfinite(v) || v <= 0)
        throw std::invalid_argument("expected a finite positive number");
    return v;
}

settings parse(int argc,char** argv) {
    settings cfg;
    bool oe_selected = false;
    for (int i=1; i<argc; ++i) {
        std::string_view arg(argv[i]);
        const auto pos=arg.find('=');
        const auto key=arg.substr(0,pos);
        if (pos==arg.npos) throw std::invalid_argument("expected --option=value: "+std::string(arg));
        const auto value=arg.substr(pos+1);
        if (arg=="--hydro=pan_dg") continue;
        if (key=="--cells") cfg.n=integer(value);
        else if (key=="--steps") cfg.steps=integer(value);
        else if (key=="--threads") cfg.threads=integer(value);
        else if (key=="--time") cfg.time=number(value);
        else if (key=="--gamma") cfg.gamma=number(value);
        else if (arg=="--backend=cuda") cfg.cuda=true;
        else if (arg=="--backend=simd") cfg.cuda=false;
        else if (arg=="--boundary=analytic") cfg.analytic=true;
        else if (arg=="--boundary=periodic") cfg.analytic=false;
        else if (arg=="--problem=wave") cfg.sod=false;
        else if (arg=="--problem=sod") cfg.sod=true;
        else if (arg=="--oe=on" || arg=="--oe=off") {
            cfg.oe = value=="on";
            oe_selected = true;
        }
        else throw std::invalid_argument("unrecognized option: "+std::string(arg));
    }
    cell_count(cfg.n);
    if (!oe_selected) cfg.oe = cfg.sod;
    if (!(cfg.gamma>1)) throw std::invalid_argument("--gamma must exceed one");
    if (cfg.analytic && (cfg.sod || cfg.oe))
        throw std::invalid_argument("analytic boundaries require the smooth wave with OE off");
    if (cfg.steps==0) {
        const double speed = cfg.sod ? std::sqrt(cfg.gamma) :
            wave_velocity+std::sqrt(cfg.gamma/0.8);
        const double steps = std::ceil(cfg.time*speed/(0.045*(2.0/cfg.n)));
        if (steps > std::numeric_limits<int>::max()) throw std::invalid_argument("too many timesteps");
        cfg.steps = std::max(1,static_cast<int>(steps));
    }
    return cfg;
}

constexpr int points=nq*nq*nq;
struct projection {
    double value[modes][points], l2[modes][points], w[points];
    constexpr projection() : value{}, l2{}, w{} {
        for (int q=0; q<points; ++q) {
            const int i=q/(nq*nq), j=q/nq%nq, k=q%nq;
            w[q]=weight(i)*weight(j)*weight(k)*0.125;
            for (int m=0; m<modes; ++m) {
                value[m][q]=basis(m,node(i),node(j),node(k));
                l2[m][q]=value[m][q]*inv_mass(m)*w[q];
            }
        }
    }
};
constexpr projection projection_table{};

void sample_wave(int n,int i,int j,int k,double t,double gamma,double* density) {
    const double dx=2.0/n;
    for (int q=0; q<points; ++q) {
        double u[fields];
        wave_state(-1+(i+0.5*(1+node(q/(nq*nq))))*dx,
                   -1+(j+0.5*(1+node(q/nq%nq)))*dx,
                   -1+(k+0.5*(1+node(q%nq)))*dx, t,gamma,u);
        density[q]=u[0];
    }
}

void initialize(const settings& cfg,double* u) {
    const auto cells=cell_count(cfg.n);
    for (int i=0; i<cfg.n; ++i) for (int j=0; j<cfg.n; ++j) for (int k=0; k<cfg.n; ++k) {
        const auto id=(std::size_t(i)*cfg.n+j)*cfg.n+k;
        double density[points];
        if (!cfg.sod) sample_wave(cfg.n,i,j,k,0.0,cfg.gamma,density);
        for (int m=0; m<modes; ++m) {
            double rho=0, momentum=0, energy;
            if (cfg.sod) {
                // Integrate the piecewise constant initial data, including a
                // discontinuity at the center of a cell on odd-sized meshes.
                const int left = 2*i+1-cfg.n;
                const bool pure_x = degree(m,1)==0 && degree(m,2)==0;
                const double jump_moment[] = {0.5,-0.75,0.0,0.4375};
                const double fraction = left==0 && pure_x ? jump_moment[degree(m,0)] :
                    double(left<0 && m==0);
                rho = 0.875*fraction+0.125*(m==0);
                energy=(0.9*fraction+0.1*(m==0))/(cfg.gamma-1);
            } else {
                for (int q=0; q<points; ++q) rho+=projection_table.l2[m][q]*density[q];
                momentum=wave_velocity*rho;
                energy=1.5*wave_velocity*momentum+(m==0 ? 1.0/(cfg.gamma-1) : 0.0);
            }
            u[m*cells+id]=rho;
            for (int a=1; a<=3; ++a) u[(a*modes+m)*cells+id]=momentum;
            u[(4*modes+m)*cells+id]=energy;
        }
    }
}

void report(const settings& cfg,const double* u,double seconds) {
    const auto cells=cell_count(cfg.n);
    const double dx=2.0/cfg.n, half=0.5*wave_pi*dx, sinc=std::sin(half)/half;
    long double mean_error=0, dg_error=0, mass=0;
    double min_rho=std::numeric_limits<double>::infinity(), min_p=min_rho;
    for (int i=0; i<cfg.n; ++i) for (int j=0; j<cfg.n; ++j) for (int k=0; k<cfg.n; ++k) {
        const auto c=(std::size_t(i)*cfg.n+j)*cfg.n+k;
        double avg[fields];
        for (int f=0; f<fields; ++f) avg[f]=u[(f*modes)*cells+c];
        const double p=pressure(avg,1.0/avg[0],cfg.gamma);
        if (!(avg[0]>0 && p>0 && std::isfinite(p) && std::isfinite(avg[0])))
            throw std::runtime_error("invalid average Euler state after advance");
        min_p=std::min(p,min_p); min_rho=std::min(avg[0],min_rho); mass+=avg[0];
        if (cfg.sod) continue;
        double exact[points];
        sample_wave(cfg.n,i,j,k,cfg.time,cfg.gamma,exact);
        const double phase=wave_pi*(-3+(i+j+k+1.5)*dx-3*wave_velocity*cfg.time);
        mean_error+=std::abs(avg[0]-(1+0.2*sinc*sinc*sinc*std::sin(phase)));
        for (int q=0; q<points; ++q) {
            double value=avg[0];
            for (int m=1; m<modes; ++m) value+=u[m*cells+c]*projection_table.value[m][q];
            if (!std::isfinite(value)) throw std::runtime_error("nonfinite DG density at quadrature node");
            dg_error+=projection_table.w[q]*std::abs(value-exact[q]);
        }
    }
    std::cout<<std::setprecision(16)<<"cells="<<cfg.n<<" steps="<<cfg.steps<<" time="<<cfg.time
             <<" dx="<<dx<<" seconds="<<seconds<<" mass="<<double(mass/cells)*8
             <<" min_avg_density="<<min_rho<<" min_avg_pressure="<<min_p;
    if (!cfg.sod) std::cout<<" density_l1="<<double(mean_error/cells)
                           <<" density_dg_l1="<<double(dg_error/cells);
    std::cout<<'\n';
}
}

int run(int argc,char** argv) {
    try {
        for (int i=1; i<argc; ++i) if (std::string_view(argv[i])=="--help") {
            std::cout<<"unitiger --hydro=pan_dg [--backend=simd|cuda] [--problem=wave|sod]\n"
                     <<"  [--cells=N] [--time=T] [--steps=S] [--gamma=G] [--threads=C]\n"
                     <<"  [--boundary=periodic|analytic] [--oe=on|off]\n";
            return 0;
        }
        const auto cfg=parse(argc,argv);
#ifndef OCTOTIGER_HAVE_CUDA
        if (cfg.cuda) throw std::invalid_argument("CUDA requires an OCTOTIGER_WITH_CUDA build");
#endif
        const double dx=2.0/cfg.n, dt=cfg.time/cfg.steps;
        auto u=allocate_field(fields*modes*cell_count(cfg.n));
        initialize(cfg,u.get());
        if (cfg.sod && !cfg.oe) apply_positivity(u.get(),cfg.n,cfg.gamma,cfg.threads);
        double seconds;
#ifdef OCTOTIGER_HAVE_CUDA
        if (cfg.cuda) seconds=advance_cuda(u.get(),cfg.n,dx,cfg.gamma,dt,cfg.steps,cfg.analytic,cfg.oe);
        else
#endif
            seconds=advance_simd(u.get(),cfg.n,dx,cfg.gamma,dt,cfg.steps,cfg.threads,cfg.analytic,cfg.oe);
        report(cfg,u.get(),seconds);
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<"Pan DG: "<<e.what()<<'\n';
        return 1;
    }
}
}

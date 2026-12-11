// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/pan_dg.hpp"
#include "octotiger/unitiger/pan_dg_oe.hpp"
#include "octotiger/unitiger/pan_dg_gravity.hpp"
#include "octotiger/unitiger/pan_dg_wave.hpp"
#include "octotiger/gravity/pan_projection.hpp"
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
enum class problem { wave, sod, polytrope, jeans };

struct settings {
    problem initial = problem::wave;
    double four_pi_G = 3*wave_pi*wave_pi;
    bool self_gravity() const { return initial==problem::polytrope || initial==problem::jeans; }
    int n = 16, steps = 0, threads = 1;
    double time = 0.02, gamma = 5.0/3.0;
    bool cuda=false,analytic=false;
    evolution_options options;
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
    bool limiter_selected=false, gravity_selected=false;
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
        else if (key=="--backend") {
            if (value!="simd" && value!="cuda") throw std::invalid_argument("unknown Pan backend");
            cfg.cuda=value=="cuda";
        }
        else if (key=="--integrator") cfg.options.integrator=parse_option<time_integrator>(value,integrator_names);
        else if (key=="--nodes") cfg.options.nodes=parse_option<node_rule>(value,node_names);
        else if (key=="--fallback" || key=="--fv-fallback")
            cfg.options.fallback=parse_option<fv_fallback>(value,fallback_names);
        else if (key=="--limiter") {
            cfg.options.limiter=parse_option<modal_limiter>(value,limiter_names);
            limiter_selected=true;
        }
        else if (arg=="--boundary=analytic") cfg.analytic=true;
        else if (arg=="--boundary=periodic") cfg.analytic=false;
        else if (arg=="--problem=wave") cfg.initial=problem::wave;
        else if (arg=="--problem=sod") cfg.initial=problem::sod;
        else if (arg=="--problem=polytrope") cfg.initial=problem::polytrope;
        else if (arg=="--problem=jeans") cfg.initial=problem::jeans;
        else if (key=="--four-pi-G") {
            cfg.four_pi_G=number(value);
            gravity_selected=true;
        }
        else if (arg=="--oe=on" || arg=="--oe=off") {
            cfg.options.limiter=value=="on" ? modal_limiter::oe : modal_limiter::none;
            limiter_selected=true;
        }
        else throw std::invalid_argument("unrecognized option: "+std::string(arg));
    }
    cell_count(cfg.n);
    if (!limiter_selected && !cfg.analytic) cfg.options.limiter=modal_limiter::oe;
    if (!(cfg.gamma>1)) throw std::invalid_argument("--gamma must exceed one");
    if (cfg.analytic && (cfg.initial!=problem::wave || cfg.options.limiter!=modal_limiter::none))
        throw std::invalid_argument("analytic boundaries require the smooth wave with OE off");
    if (!gravity_selected && cfg.initial==problem::jeans)
        cfg.four_pi_G=6*wave_pi*wave_pi;
    if (gravity_selected && !cfg.self_gravity())
        throw std::invalid_argument("--four-pi-G requires the polytrope or jeans problem");
    if (cfg.self_gravity() && cfg.analytic) throw std::invalid_argument("Self-gravity requires periodic boundaries");
    if (cfg.steps==0) {
        // Bound the initial acoustic speed and resolve the free-fall time.
        const double gravity_speed = cfg.initial==problem::polytrope ?
            std::sqrt(cfg.gamma*1.2*cfg.four_pi_G/(6*wave_pi*wave_pi)) : 1.0;
        const double speed = cfg.self_gravity() ?
            std::max(gravity_speed,std::sqrt(cfg.four_pi_G)*2/cfg.n) :
            (cfg.initial==problem::sod) ? std::sqrt(cfg.gamma) :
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
        if (cfg.initial!=problem::sod) sample_wave(cfg.n,i,j,k,0.0,cfg.gamma,density);
        for (int m=0; m<modes; ++m) {
            double rho=0, momentum=0, energy;
            if (cfg.initial==problem::sod) {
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

// On the neutralized periodic cube, Δ cos(k·x) = -|k|² cos(k·x).
// Thus phi_eq=-4πG(rho_eq-1)/|k|² and p_eq=4πG rho_eq²/(2|k|²)
// satisfy grad(p_eq)=-rho_eq grad(phi_eq), including transverse derivatives.
void initialize_gravity(const settings& cfg, double* state, double* rho_eq, double* p_eq) {
    const auto cells = cell_count(cfg.n);
    const double dx = 2.0/cfg.n;
    const bool hydrostatic = cfg.initial==problem::polytrope;
    for (std::size_t c=0; c<cells; ++c) {
        const int i=c/cfg.n/cfg.n, j=c/cfg.n%cfg.n, k=c%cfg.n;
        double densities[points], pressures[points];
        for (int q=0; q<points; ++q) {
            const double phase=wave_pi*(-3+dx*(i+j+k+1.5+0.5*(node(q/(nq*nq))
                +node(q/nq%nq)+node(q%nq))));
            densities[q]=1+(hydrostatic ? 0.2 : 0.01)*std::cos(phase);
            pressures[q]=hydrostatic ? cfg.four_pi_G*densities[q]*densities[q]/
                (6*wave_pi*wave_pi) : densities[q]/cfg.gamma;
        }
        for (int m=0; m<modes; ++m) {
            double rho=0, p=0;
            for (int q=0; q<points; ++q) {
                rho+=projection_table.l2[m][q]*densities[q];
                p+=projection_table.l2[m][q]*pressures[q];
            }
            const auto id=m*cells+c;
            rho_eq[id]=hydrostatic ? rho : double(m==0);
            p_eq[id]=hydrostatic ? p : double(m==0)/cfg.gamma;
            state[id]=rho;
            for (int f=1; f<=3; ++f) state[f*modes*cells+id]=0;
            state[4*modes*cells+id]=p/(cfg.gamma-1);
        }
        if (cfg.options.nodes==node_rule::lobatto &&
                limit_positive_cell(state+c,cells,cfg.gamma,nullptr,cfg.options.nodes)<1 && hydrostatic) {
            for (int m=0;m<modes;++m) {
                const auto id=m*cells+c;
                rho_eq[id]=state[id];
                p_eq[id]=(cfg.gamma-1)*state[4*modes*cells+id];
                state[4*modes*cells+id]=p_eq[id]/(cfg.gamma-1);
            }
        }
    }
}

void report(const settings& cfg,const double* u,double seconds,double total_energy=0) {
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
        if (cfg.initial!=problem::wave) continue;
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
    if (cfg.initial==problem::wave) std::cout<<" density_l1="<<double(mean_error/cells)
                           <<" density_dg_l1="<<double(dg_error/cells);
    if (cfg.self_gravity()) std::cout<<" total_energy="<<total_energy;
    std::cout<<'\n';
}
}

int run(int argc,char** argv) {
    try {
        for (int i=1; i<argc; ++i) if (std::string_view(argv[i])=="--help") {
            std::cout<<"unitiger --hydro=pan_dg [--backend=simd|cuda] [--problem=wave|sod|polytrope|jeans]\n"
                     <<"  [--cells=N] [--time=T] [--steps=S] [--gamma=G] [--threads=C]\n"
                     <<"  [--boundary=periodic|analytic] [--limiter=none|oe|linear] [--oe=on|off] [--four-pi-G=K]\n"
                     <<"  [--integrator=ssprk3|ssprk54|ssprk104|ader] [--nodes=legendre|lobatto] [--fallback=off|auto|always]\n";
            return 0;
        }
        const auto cfg=parse(argc,argv);
#ifndef OCTOTIGER_HAVE_CUDA
        if (cfg.cuda) throw std::invalid_argument("CUDA requires an OCTOTIGER_WITH_CUDA build");
#endif
        const double dx=2.0/cfg.n, dt=cfg.time/cfg.steps;
        auto u=allocate_field(fields*modes*cell_count(cfg.n));
        if (cfg.self_gravity()) {
            const auto count=modes*cell_count(cfg.n);
            auto rho_eq=allocate_field(count), p_eq=allocate_field(count);
            initialize_gravity(cfg,u.get(),rho_eq.get(),p_eq.get());
            double seconds, total_energy;
#ifdef OCTOTIGER_HAVE_CUDA
            if (cfg.cuda) seconds=advance_gravity_cuda(u.get(),rho_eq.get(),p_eq.get(),
                cfg.n,dx,cfg.gamma,cfg.four_pi_G,dt,cfg.steps,&total_energy,cfg.options);
            else
#endif
                seconds=advance_gravity_simd(u.get(),rho_eq.get(),p_eq.get(),cfg.n,dx,
                    cfg.gamma,cfg.four_pi_G,dt,cfg.steps,cfg.threads,&total_energy,cfg.options);
            report(cfg,u.get(),seconds,total_energy);
            return 0;
        }
        initialize(cfg,u.get());
        if (cfg.initial==problem::sod && cfg.options.limiter==modal_limiter::none) apply_positivity(u.get(),cfg.n,cfg.gamma,cfg.threads);
        double seconds;
#ifdef OCTOTIGER_HAVE_CUDA
        if (cfg.cuda) seconds=advance_cuda(u.get(),cfg.n,dx,cfg.gamma,dt,cfg.steps,cfg.analytic,cfg.options);
        else
#endif
            seconds=advance_simd(u.get(),cfg.n,dx,cfg.gamma,dt,cfg.steps,cfg.threads,cfg.analytic,cfg.options);
        report(cfg,u.get(),seconds);
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<"Pan DG: "<<e.what()<<'\n';
        return 1;
    }
}
}

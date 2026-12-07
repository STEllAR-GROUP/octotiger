// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace cweno_cases {

inline V conserved(double density, double vx, double vy, double pressure) {
    return {density, density*vx, density*vy,
        pressure/(gamma_gas-1.0) + 0.5*density*(vx*vx+vy*vy)};
}

// Mean and Legendre first coefficient of the interval indicator in cell i.
inline std::array<double,2> segment(int i, int n, double left, double right) {
    const double a=std::clamp(n*left-i,0.0,1.0);
    const double b=std::clamp(n*right-i,0.0,1.0);
    return {b-a, 3*(b-a)*(a+b-1)};
}

inline void add_rectangle(Cell& cell, const V& state,
        const std::array<double,2>& x, const std::array<double,2>& y) {
    for (int k=0; k<4; ++k) {
        cell.a[k] += state[k]*x[0]*y[0];
        cell.bx[k] += state[k]*x[1]*y[0];
        cell.by[k] += state[k]*x[0]*y[1];
    }
}

// Exact traveling isentropic Euler vortex. In its translating frame prescribe
// the enthalpy h = h_inf - 0.2 exp[-4s/(1-s)], s=r^2/R^2, for s < 1.
// Radial balance gives v_theta^2 = r dh/dr and p=rho^gamma. Uniform exterior
// and interior match to every order at R, so periodization introduces no seam.
inline Cell vortex_cell(int i, int j, int n, double time) {
    constexpr double radius=0.375, enthalpy_deficit=0.2, vx=0.35, vy=0.2;
    constexpr std::array<double,8> node={
        -0.9602898564975363,-0.7966664774136267,-0.5255324099163290,-0.1834346424956498,
         0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363};
    constexpr std::array<double,8> weight={
        0.1012285362903763,0.2223810344533745,0.3137066458778873,0.3626837833783620,
        0.3626837833783620,0.3137066458778873,0.2223810344533745,0.1012285362903763};
    const V background=conserved(1,vx,vy,1);
    Cell cell{background,V{},V{}};
    const double half_width=0.5/n;
    const double xc=std::remainder((i+0.5)/n-0.5-vx*time,1.0);
    const double yc=std::remainder((j+0.5)/n-0.5-vy*time,1.0);
    const double nearest_x=std::max(0.0,std::abs(xc)-half_width);
    const double nearest_y=std::max(0.0,std::abs(yc)-half_width);
    if (nearest_x*nearest_x+nearest_y*nearest_y >= radius*radius) return cell;
    for (int b=0; b<8; ++b) for (int a=0; a<8; ++a) {
        const double x=std::remainder(xc+half_width*node[a],1.0);
        const double y=std::remainder(yc+half_width*node[b],1.0);
        const double s=(x*x+y*y)/(radius*radius);
        if (s >= 1) continue;
        const double shape=std::exp(-2*s/(1-s));
        const double spin=std::sqrt(8*enthalpy_deficit)/radius*shape/(1-s);
        const double temperature=1-(gamma_gas-1)/gamma_gas*enthalpy_deficit*shape*shape;
        const double density=std::pow(temperature,1/(gamma_gas-1));
        const V state=conserved(density,vx-spin*y,vy+spin*x,density*temperature);
        const double fraction=0.25*weight[a]*weight[b];
        for (int k=0; k<4; ++k) {
            const double du=fraction*(state[k]-background[k]);
            cell.a[k]+=du;
            cell.bx[k]+=3*node[a]*du;
            cell.by[k]+=3*node[b]*du;
        }
    }
    return cell;
}

// Exact integral of the density in the ideal-gas Sod solution, divided by cell width.
inline double sod_density_mean(int i, int n, double time) {
    const double x0=double(i)/n, x1=double(i+1)/n;
    if (time==0) return 0.125 + 0.875*segment(i,n,0,0.5)[0];
    // Root of the left rarefaction/right shock matching equation for these data.
    constexpr double pstar=0.30313017805064685;
    const double g=gamma_gas, c0=std::sqrt(g), mu=(g-1)/(g+1);
    const double ustar=2*c0/(g-1)*(1-std::pow(pstar,(g-1)/(2*g)));
    const double rhol=std::pow(pstar,1/g);
    const double rhor=0.125*(pstar+mu*0.1)/(0.1+mu*pstar);
    const double head=0.5-time*c0;
    const double tail=0.5+time*(ustar-std::sqrt(g*pstar/rhol));
    const double contact=0.5+time*ustar;
    const double shock=0.5+time*ustar/(1-0.125/rhor);
    auto length=[=](double a,double b) {
        return std::max(0.0,std::min(b,x1)-std::max(a,x0));
    };
    double mass=length(0,head) + rhol*length(tail,contact)
        + rhor*length(contact,shock) + 0.125*length(shock,1);
    const double a=std::max(head,x0), b=std::min(tail,x1);
    if (a<b) {
        const double exponent=1+2/(g-1);
        auto primitive=[=](double x) {
            const double shape=1-mu-mu*(x-0.5)/(time*c0);
            return -time*c0/(mu*exponent)*std::pow(shape,exponent);
        };
        mass+=primitive(b)-primitive(a);
    }
    return n*mass;
}

} // namespace cweno_cases

inline void initialize(std::vector<Cell>& u,int n,const std::string& name,double time=0) {
    using namespace cweno_cases;
    if (name!="wave" && name!="sod" && name!="quad" && name!="blast" && name!="slope" && name!="rarefaction" && name!="vortex")
        throw std::invalid_argument("unknown initial condition: "+name);
    if (time!=0 && name!="wave" && name!="vortex")
        throw std::invalid_argument("only wave and vortex have complete evolved reference states");
    u.resize(static_cast<std::size_t>(n)*n);
    const double pi=std::acos(-1.0), kh=pi/n;
    const double sinc=std::sin(kh)/kh;
    const double wave_mean=0.2*sinc*sinc;
    const double wave_b=0.6*sinc*(sinc-std::cos(kh))/kh;
    const V contact_mode=conserved(1,0.7,0.3,0);
    // Lax–Liu configuration 3. See Ahmad et al., AIAA Aviation 2023, slides 6–7.
    // https://ntrs.nasa.gov/api/citations/20230005266/downloads/aiaa-2023-cst-ver3.pdf
    const V sw=conserved(0.138,1.206,1.206,0.029), se=conserved(0.5323,0,1.206,0.3);
    const V nw=conserved(0.5323,1.206,0,0.3), ne=conserved(1.5,0,0,1.5);
    for (int j=0; j<n; ++j) for (int i=0; i<n; ++i) {
        Cell cell{V{}, V{}, V{}};
        if (name=="vortex") {
            cell=vortex_cell(i,j,n,time);
        } else if (name=="wave" || name=="slope") {
            const double phase=2*pi*((i+j+1.0)/n-time);
            const double density=name=="wave" ? 1+wave_mean*std::sin(phase) : 1;
            const double slope_x=name=="wave" ? wave_b*std::cos(phase) : 0.35;
            cell.a=conserved(density,0.7,0.3,1);
            for (int k=0; k<4; ++k) {
                cell.bx[k]=slope_x*contact_mode[k];
                cell.by[k]=name=="wave" ? cell.bx[k] : 0;
            }
        } else if (name=="sod") {
            add_rectangle(cell,conserved(1,0,0,1),segment(i,n,0,0.5),{1,0});
            add_rectangle(cell,conserved(0.125,0,0,0.1),segment(i,n,0.5,1),{1,0});
        } else if (name=="rarefaction") {
            // Symmetric double rarefaction (the 1–2–3 problem), with a low-pressure central state.
            add_rectangle(cell,conserved(1,-2,0,0.4),segment(i,n,0,0.5),{1,0});
            add_rectangle(cell,conserved(1, 2,0,0.4),segment(i,n,0.5,1),{1,0});
        } else if (name=="quad") {
            const auto left=segment(i,n,0,0.5), right=segment(i,n,0.5,1);
            const auto bottom=segment(j,n,0,0.5), top=segment(j,n,0.5,1);
            add_rectangle(cell,sw,left,bottom);
            add_rectangle(cell,se,right,bottom);
            add_rectangle(cell,nw,left,top);
            add_rectangle(cell,ne,right,top);
        } else {
            cell.a=conserved(1,0,0,0.01);
            const V jump=conserved(0,0,0,1000-0.01);
            add_rectangle(cell,jump,segment(i,n,0.375,0.625),segment(j,n,0.375,0.625));
        }
        u[i+n*j]=cell;
    }
}

inline double sod_l1(const std::vector<Cell>& u,int n,double time) {
    double sum=0;
    for (int i=0; i<n; ++i) {
        const double exact=cweno_cases::sod_density_mean(i,n,time);
        for (int j=0; j<n; ++j) sum+=std::abs(u[i+n*j].a[0]-exact);
    }
    return sum/(double(n)*n);
}

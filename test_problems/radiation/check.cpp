// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

// Independent smoke checks for uniform Cartesian radiation checkpoints.
// Run check <case> <initial.silo> <final.silo> [expected_time]. Read one leaf at a time.
#include <silo.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;
namespace fs = std::filesystem;
using File = unique_ptr<DBfile, decltype(&DBClose)>;
using Var = unique_ptr<DBquadvar, decltype(&DBFreeQuadvar)>;
constexpr double c = 2.99792458e10, arad = 4*5.67051e-5/c, kelvin = 1.6733e-24/(3*1.380658e-16);
constexpr double pi = 3.14159265358979323846, width = .2, amplitude = .01;
enum { rho, sx, sy, sz, egas, tau, er, fx, fy, fz, nf };
using Cell = array<double,nf>;
using Moments = array<double,4>;

void require(bool test, const char* msg) { if (!test) throw runtime_error(msg); }
File open_db(const fs::path& path) {
    File db(DBOpen(path.c_str(), DB_UNKNOWN, DB_READ), DBClose);
    if (!db) throw runtime_error("Cannot read " + path.string());
    return db;
}

// Linearized M1 around E=1, F=0: E''+5 E'+|k|^2 E/3=0,
// F'+5 F=-grad E/3. Fourier transform the *cell averages* in each
// direction. The symmetric pulse has no Nyquist mode. For n > 40 the
// first omitted Fourier envelope is exp(-(pi*20*.2/2)^2) < 8e-18.
// Contract z, y, x in turn so the reference needs no 3-D field or FFT.
struct Pulse {
    int m = 0;
    vector<double> g;
    vector<array<double,2>> basis, mode;
    vector<array<double,3>> plane;
    vector<Moments> line;

    void init(int n, double time) {
        double dx = 2./n;
        g.reserve(n);
        for (int i=0; i<n; ++i) {
            double a = 0;
            for (int j=-1; j<=1; ++j) {
                double x = -1 + i*dx + 2*j;
                a += erf((x+dx)/width)-erf(x/width);
            }
            g.push_back(.5*sqrt(pi)*width*a/dx);
        }
        if (time==0) return;
        m = min(20,n/2);
        basis.reserve(m*n);
        for (int p=0; p<m; ++p) {
            double k = pi*p, a = 0;
            for (int i=0; i<n; ++i) a += g[i]*cos(k*((i+.5)*dx-1));
            a *= (p ? 2. : 1.)/n;
            for (int i=0; i<n; ++i) {
                double x = k*((i+.5)*dx-1);
                basis.push_back({a*cos(x), a*k*sin(x)});
            }
        }
        mode.reserve(3*(m-1)*(m-1)+1);
        const double decay = exp(-2.5*time);
        for (int s=0; s<=3*(m-1)*(m-1); ++s) {
            double d = 6.25 - pi*pi*s/3, w = sqrt(abs(d));
            double b = decay*(d>0 ? sinh(w*time) : sin(w*time))/w;
            mode.push_back({decay*(d>0 ? cosh(w*time) : cos(w*time))+2.5*b, b/3});
        }
        plane.reserve(m*m);
        line.reserve(m);
    }
    void at_z(int k) {
        plane.clear();
        for (int p=0; p<m; ++p) for (int q=0; q<m; ++q) {
            array<double,3> sum{};
            for (int r=0; r<m; ++r) {
                auto [u,v] = basis[r*g.size()+k];
                auto [a,b] = mode[p*p+q*q+r*r];
                sum[0] += u*a; sum[1] += u*b; sum[2] += v*b;
            }
            plane.push_back(sum);
        }
    }
    void at_y(int j) {
        line.clear();
        for (int p=0; p<m; ++p) {
            Moments sum{};
            for (int q=0; q<m; ++q) {
                auto [u,v] = basis[q*g.size()+j];
                auto [a,b,f] = plane[p*m+q];
                sum[0] += u*a; sum[1] += u*b; sum[2] += v*b; sum[3] += u*f;
            }
            line.push_back(sum);
        }
    }
    Moments at(int i, int j, int k) const {
        if (!m) return {amplitude*g[i]*g[j]*g[k],0,0,0};
        Moments sum{};
        for (int p=0; p<m; ++p) {
            auto [u,v] = basis[p*g.size()+i];
            auto [a,b,y,z] = line[p];
            sum[0] += u*a; sum[1] += v*b; sum[2] += u*y; sum[3] += u*z;
        }
        for (auto& x : sum) x *= amplitude;
        return sum;
    }
};

struct Stats {
    int n = 0;
    double time, reduced = 0, gas_T = 0, rad_T = 0, wall_rho = 0, wall_v = 0, planar = 0;
    long double total = 0, excess = 0, e_err = 0, f_err = 0, e_norm = 0, f_norm = 0;
};

Stats read_file(const string& problem, const fs::path& path, bool initial) {
    const bool gauss = problem=="gaussian_pulse";
    const double speed = problem=="subcritical_shock" ? 6e5 : problem=="supercritical_shock" ? 2e6 : 0;
    const double half = gauss ? 1 : speed ? 3.5e10 : 2.5e14;
    const double light = gauss ? 1 : c;
    Stats s;
    auto file = open_db(path);
    require(DBGetVarType(file.get(),"cgs_time")==DB_DOUBLE && DBGetVarLength(file.get(),"cgs_time")==1 &&
        DBReadVar(file.get(),"cgs_time",&s.time)==0 && isfinite(s.time) && (initial ? s.time==0 : s.time>0),
        "Invalid snapshot time");
    if (gauss && !initial) require(abs(s.time-.2)<1.e-10,"Gaussian comparison requires t=0.2");
    unique_ptr<DBmultimesh, decltype(&DBFreeMultimesh)> mesh(
        DBGetMultimesh(file.get(),"quadmesh"), DBFreeMultimesh);
    require(mesh && mesh->nblocks>0,"Missing multimesh");
    int nb = lround(cbrt(mesh->nblocks));
    require(nb*nb*nb==mesh->nblocks,"Expected uniform mesh");
    vector<bool> seen(mesh->nblocks);
    vector<optional<Cell>> column;
    Pulse pulse;
    File data(nullptr,DBClose);
    string last;
    double dx = 0;
    for (int leaf=0; leaf<mesh->nblocks; ++leaf) {
        string ref = mesh->meshnames[leaf];
        auto sep = ref.rfind(":/");
        require(sep!=string::npos,"Bad mesh reference");
        string group = ref.substr(0,sep), prefix = ref.substr(sep+1,ref.rfind('/')-sep);
        if (last!=group) { data=open_db(path.parent_path()/group); last=group; }
        unique_ptr<DBquadmesh, decltype(&DBFreeQuadmesh)> q(
            DBGetQuadmesh(data.get(),ref.c_str()+sep+1), DBFreeQuadmesh);
        require(q && q->datatype==DB_DOUBLE && q->ndims==3 && q->coordtype==DB_COLLINEAR,"Bad quadmesh");
        int b = q->dims[0]-1;
        if (leaf==0) {
            s.n = b*nb;
            require(s.n>0 && !(s.n%2),"Expected even number of zones per axis");
            dx = 2*half/s.n;
            if (gauss) pulse.init(s.n,s.time);
            if (speed) column.resize(s.n);
        }
        require(b*nb==s.n,"Mixed refinement levels");
        int lo[3];
        for (int d=0; d<3; ++d) {
            auto x = static_cast<double*>(q->coords[d]);
            require(x && q->dims[d]==b+1 && isfinite(x[0]),"Invalid coordinate axis");
            lo[d] = lround((x[0]+half)/dx);
            require(lo[d]>=0 && lo[d]+b<=s.n && lo[d]%b==0,"Bad block location");
            for (int i=0; i<=b; ++i)
                require(abs((x[i]+half)/dx-lo[d]-i)<1.e-7,"Wrong box size or nonuniform mesh");
        }
        int block = (lo[0]+nb*(lo[1]+nb*lo[2]))/b;
        require(!seen[block],"Duplicate leaf");
        seen[block] = true;
        auto field = [&](const char* name) {
            Var v(DBGetQuadvar(data.get(),(prefix+name).c_str()),DBFreeQuadvar);
            if (!(v && v->vals && v->vals[0] && v->datatype==DB_DOUBLE && v->nvals==1 &&
                    v->nels==b*b*b && v->centering==DB_ZONECENT))
                throw runtime_error("Bad field " + prefix + name);
            return v;
        };
        Var fields[] = {field("rho_1"),field("sx"),field("sy"),field("sz"),field("egas"),
                        field("tau"),field("er"),field("fx"),field("fy"),field("fz")};
        int pos = 0;
        for (int k=lo[2]; k<lo[2]+b; ++k) {
            if (pulse.m) pulse.at_z(k);
            for (int j=lo[1]; j<lo[1]+b; ++j) {
                if (pulse.m) pulse.at_y(j);
                for (int i=lo[0]; i<lo[0]+b; ++i,++pos) {
                    Cell u;
                    for (int a=0; a<nf; ++a) {
                        u[a] = static_cast<double*>(fields[a]->vals[0])[pos];
                        require(isfinite(u[a]),"Nonfinite field");
                    }
                    double p2 = u[sx]*u[sx]+u[sy]*u[sy]+u[sz]*u[sz];
                    require(u[rho]>0 && u[tau]>0 && u[egas]>.5*p2/u[rho] && u[er]>0,"Nonpositive state");
                    double f = hypot(u[fx],u[fy],u[fz])/(light*u[er]);
                    require(f<=1+1.e-12,"Unrealizable radiation flux");
                    s.reduced = max(s.reduced,f);
                    if (gauss) {
                        auto ref_u = pulse.at(i,j,k);
                        s.excess += u[er]-1;
                        s.e_err += abs((u[er]-1)-ref_u[0]);
                        s.e_norm += abs(ref_u[0]);
                        for (int d=0; d<3; ++d) {
                            s.f_err += abs(u[fx+d]-ref_u[1+d]);
                            s.f_norm += abs(ref_u[1+d]);
                        }
                    } else if (speed) {
                        if (!column[i]) column[i] = u;
                        auto& v = *column[i];
                        for (int a=0; a<nf; ++a) {
                            double scale = a>=fx ? c*v[er] : a>=sx && a<=sz ? v[rho]*speed : v[a];
                            s.planar = max(s.planar,abs(u[a]-v[a])/scale);
                        }
                    } else {
                        require(p2==0 && abs(pow(u[tau],5./3)/u[egas]-1)<1.e-10,
                            "Static sphere gas moved or lost thermal consistency");
                        if (initial) {
                            const double temp = kelvin*u[egas]/u[rho];
                            require(abs(arad*pow(temp,4)/u[er]-1)<1.e-10,"Sphere did not start in LTE");
                        }
                        s.total += (long double)u[er]+u[egas];
                        if (abs(2*i+1-s.n)==1 && abs(2*j+1-s.n)==1 && abs(2*k+1-s.n)==1) {
                            s.gas_T += kelvin*pow(u[tau],5./3)/u[rho]/8;
                            s.rad_T += sqrt(sqrt(u[er]/arad))/8;
                        }
                    }
                }
            }
        }
    }
    cout << problem << " N=" << s.n << " t=" << s.time << " max_F_over_cE=" << s.reduced;
    if (gauss) {
        s.excess *= dx*dx*dx;
        s.e_err /= s.e_norm;
        if (!initial) s.f_err /= s.f_norm;
        cout << " integral_E_minus_1=" << s.excess << " E_pulse_rel_L1=" << s.e_err
             << (initial ? " F_L1=" : " F_rel_L1=") << s.f_err;
    } else if (speed) {
        s.wall_rho = (*column[0])[rho];
        s.wall_v = (*column[0])[sx]/s.wall_rho;
        cout << " planar_error=" << s.planar << " wall_rho=" << s.wall_rho << " wall_vx=" << s.wall_v;
        if (initial) for (int i=0; i<s.n; ++i) {
            auto& v = *column[i];
            double t = 85 - 75*(i+.5)/s.n, d = 37.5/s.n;
            double energy = arad*(pow(t,4)+2*t*t*d*d+pow(d,4)/5);
            double gas = v[rho]*(t/kelvin+.5*speed*speed);
            require(abs(v[rho]/7.78e-10-1)<1.e-10 && abs(v[sx]/(v[rho]*speed)+1)<1.e-10 &&
                v[sy]==0 && v[sz]==0 && abs(v[egas]/gas-1)<1.e-10 &&
                abs(kelvin*pow(v[tau],5./3)/(v[rho]*t)-1)<1.e-10 && abs(v[er]/energy-1)<1.e-10 &&
                abs(v[fx]/(speed*energy)+4./3)<1.e-10 && v[fy]==0 && v[fz]==0,"Wrong shock setup");
        }
        require((*column.back())[sx]<0,"Missing inflow");
    } else {
        s.total *= dx*dx*dx;
        cout << " total_erg=" << s.total << " center_Trad_K=" << s.rad_T << " center_Tgas_K=" << s.gas_T;
    }
    cout << '\n';
    return s;
}

int main(int argc, char** argv) try {
    require(argc==4 || argc==5,"usage: check <case> <initial.silo> <final.silo> [expected_time]");
    string problem = argv[1];
    require(problem=="gaussian_pulse" || problem=="ensman_heating" || problem=="ensman_cooling" ||
        problem=="subcritical_shock" || problem=="supercritical_shock","Unknown radiation problem");
    cout << setprecision(12);
    Stats a = read_file(problem,argv[2],true), b = read_file(problem,argv[3],false);
    require(a.n==b.n,"Changed resolution");
    if (argc==5) {
        double expected = stod(argv[4]);
        require(expected>0 && abs(b.time-expected)<=1.e-11*expected,"Wrong final time");
    }
    if (problem=="gaussian_pulse") {
        auto drift = abs(b.excess/a.excess-1);
        cout << "pulse_integral_relative_drift=" << drift << '\n';
        require(a.e_err<1.e-9 && a.f_err==0,"Wrong initial Gaussian");
        require(drift<1.e-7,"Pulse integral not conserved");
        require(b.e_err<.25 && b.f_err<.5,"Large error vs linearized M1");
    } else if (problem=="ensman_heating" || problem=="ensman_cooling") {
        int sign = problem=="ensman_heating" ? 1 : -1;
        cout << "delta_total_erg=" << b.total-a.total << " delta_center_Trad_K=" << b.rad_T-a.rad_T << '\n';
        require(sign*(b.total-a.total)>0 && sign*(b.rad_T-a.rad_T)>0,"Wrong energy or central radiation trend");
        if (sign==1) {
            require(b.gas_T>a.gas_T,"Central gas did not heat");
            require(b.total-a.total<=1.01e38*b.time,"Energy gain exceeds injected energy");
        }
    } else {
        require(max(a.planar,b.planar)<1.e-8,"Lost planar symmetry");
        require(b.wall_rho>a.wall_rho && b.wall_v>a.wall_v,"No compression and deceleration at reflecting wall");
    }
    return 0;
} catch (const exception& e) {
    cerr << "Radiation check failed: " << e.what() << '\n';
    return 1;
}

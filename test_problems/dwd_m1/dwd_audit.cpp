// See README.md for compilation with the WD math library.
// ./dwd_audit /path/to/final.silo [dual_energy_sw2] > final.json
// Octo-Tiger CGS WD checkpoints, carbon or CO/He/CO/He/He tracers. Read one AMR leaf at a time.
#include "octotiger/wd_asinh.hpp"
#include <silo.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

using namespace std;
namespace fs = std::filesystem;
using File = unique_ptr<DBfile, decltype(&DBClose)>;
using Var = unique_ptr<DBquadvar, decltype(&DBFreeQuadvar)>;
constexpr double c = 2.99792458e10, solar = 1.989e33;
constexpr double kelvin = (2.0/3) * 1.6733e-24 / 1.380658e-16;

void check(bool ok, string const& msg) { if (!ok) throw runtime_error(msg); }
File open_db(fs::path const& path) {
    File f(DBOpen(path.c_str(), DB_UNKNOWN, DB_READ), DBClose);
    check(bool(f), "Cannot read " + path.string());
    return f;
}

template<class T> T scalar(DBfile* f, const char* name) {
    const int t = DBGetVarType(f, name);
    const bool valid = is_same_v<T, double> ? t == DB_DOUBLE :
        t == DB_LONG_LONG || (t == DB_LONG && sizeof(long) == sizeof(T));
    T x;
    check(valid && DBGetVarLength(f, name)==1 && DBReadVar(f, name, &x)==0,
          string("Missing or invalid ") + name);
    return x;
}

struct Range {
    double lo = numeric_limits<double>::infinity(), hi = -lo;
    void add(double x) { lo = min(lo,x); hi = max(hi,x); }
    friend ostream& operator<<(ostream& o, Range r) {
        if (r.lo > r.hi) return o << "null";
        return o << '[' << r.lo << ", " << r.hi << ']';
    }
};

// Match the two branches in octotiger/roe.hpp.
double cold(double rho, double a, double b) {
    const double x = pow(rho / b, 1.0/3);
    if (x < .01) return 2.4 * a * pow(x,5);
    const double y = sqrt(x*x+1);
    const double p = a * (x*(2*x*x-3)*y + 3*octotiger_wd_asinh(x));
    return max(8*a/b*(y-1)*rho - p, 0.);
}

struct Stats {
    long long cells=0, negative_gas=0, nonpositive_raw=0, tracer=0, unphysical_flux=0, superluminal=0;
    long double mass=0, negative_gas_mass=0, rad=0, primary=0, donor=0, filler=0;
    Range density, gas, tau, temp, temp_tau, energy, flux, reduced, speed, raw;
    void add(double dv, double a, double b, double vac, double t, double den, double egas, double eth,
             double heat, double er, double f, double v, bool fallback, double mu) {
        ++cells;
        mass += den * dv; primary += a * dv; donor += b * dv; filler += vac * dv; rad += er * dv;
        density.add(den); tau.add(t); energy.add(er); flux.add(f); speed.add(v);
        gas.add(egas);
        if (egas < 0) {
            ++negative_gas;
            negative_gas_mass += den * dv;
        }
        raw.add(eth); nonpositive_raw += eth <= 0; tracer += fallback;
        const double reduced_flux = f / (c*er);
        reduced.add(reduced_flux);
        temp_tau.add(kelvin*mu*(heat/den));
        temp.add(kelvin*mu*((fallback ? heat : eth)/den));
        unphysical_flux += reduced_flux > 1+1e-12;
        superluminal += v >= 1;
    }
    void print() const {
        cout << "{\n    \"cells\": " << cells << ", \"mass_g\": " << mass
             << ", \"primary_g\": " << primary << ", \"donor_g\": " << donor
             << ", \"filler_g\": " << filler << ",\n    \"radiation_erg\": " << rad
             << ", \"rho_g_cm3\": " << density << ", \"tau\": " << tau
             << ",\n    \"T_from_tau_K\": " << temp_tau << ", \"T_source_K\": " << temp
             << ",\n    \"er_erg_cm3\": " << energy << ", \"flux_erg_cm2_s\": " << flux
             << ",\n    \"flux_over_cE\": " << reduced << ", \"v_over_c\": " << speed
             << ",\n    \"egas_erg_cm3\": " << gas << ", \"negative_egas_cells\": " << negative_gas
             << ", \"negative_egas_mass_g\": " << negative_gas_mass
             << ",\n    \"raw_thermal_erg_cm3\": " << raw
             << ", \"raw_nonpositive_cells\": " << nonpositive_raw
             << ", \"source_uses_tau_cells\": " << tracer << ",\n    \"flux_violations\": " << unphysical_flux
             << ", \"superluminal_cells\": " << superluminal << "\n  }";
    }
};

int main(int argc, char** argv) try {
    check(argc==2 || argc==3, "usage: dwd_audit checkpoint.silo [dual_energy_sw2]");
    const double sw2 = argc==3 ? stod(argv[2]) : .1;
    check(isfinite(sw2) && sw2>0, "Invalid dual_energy_sw2");
    fs::path path = argv[1];
    auto file = open_db(path);
    auto real = [&](const char* s){ return scalar<double>(file.get(), s); };
    auto number = [&](const char* s){ return scalar<long long>(file.get(), s); };
    check(number("version")>=113 && number("problem")==0 && number("eos")==1 && number("n_species")==5
          && number("hydro") && number("gravity") && number("radiation")
          && real("code_to_g")==1 && real("code_to_cm")==1 && real("code_to_s")==1,
          "Expected a 5-species CGS DWD checkpoint with WD EOS, hydro, gravity and radiation");
    auto read_species = [&](const char* name, double (&x)[5]) {
#ifndef NDEBUG
        fill_n(x, 5, numeric_limits<double>::signaling_NaN());
#endif
        check(DBGetVarType(file.get(),name)==DB_DOUBLE && DBGetVarLength(file.get(),name)==5
              && DBReadVar(file.get(),name,x)==0, name);
    };
    double mass[5], charge[5], hydrogen[5], metals[5];
    read_species("atomic_mass",mass);
    read_species("atomic_number",charge);
    read_species("X",hydrogen);
    read_species("Z",metals);
    bool carbon = true, layered = true;
    for (int i=0; i<5; ++i) {
        const bool core = i==0 || i==2;
        carbon &= mass[i]==12 && charge[i]==6 && hydrogen[i]==0 && metals[i]==1;
        layered &= abs(mass[i]-(core ? 96./7 : 4))<1.e-12 && abs(charge[i]-(core ? 48./7 : 2))<1.e-12
                   && hydrogen[i]==0 && metals[i]==(core ? 1 : 0);
    }
    check(carbon || layered, "Expected carbon or CO/He/CO/He/He composition");
    const double A=real("wd_eos_a"), B=real("wd_eos_b");
    unique_ptr<DBmultimesh, decltype(&DBFreeMultimesh)> mesh(DBGetMultimesh(file.get(), "quadmesh"), DBFreeMultimesh);
    check(mesh && mesh->nblocks>0 && mesh->nblocks==number("leaf_count"), "Bad leaf count");
    Stats all, stellar, filler;
    long long nonfinite=0, nonpositive=0, negative_species=0;
    long double volume=0, primary_core=0, primary_env=0, donor_core=0, donor_env=0;
    double min_dx=numeric_limits<double>::infinity();
    File data(nullptr,DBClose);
    string last;
    for (int i=0; i<mesh->nblocks; ++i) {
        const string ref = mesh->meshnames[i];
        auto sep=ref.rfind(":/");
        check(sep!=string::npos, ref);
        auto group=ref.substr(0,sep);
        if (group!=last) { data=open_db(path.parent_path()/group); last=group; }
        auto prefix=ref.substr(sep+1, ref.rfind('/')-sep);
        unique_ptr<DBquadmesh, decltype(&DBFreeQuadmesh)> q(
            DBGetQuadmesh(data.get(),ref.c_str()+sep+1), DBFreeQuadmesh);
        check(q && q->datatype==DB_DOUBLE && q->ndims==3 && q->coordtype==DB_COLLINEAR, ref);
        int n=1;
        double dv=1;
        for (int j=0; j<3; ++j) {
            auto x=static_cast<double*>(q->coords[j]);
            auto m=q->dims[j]-1;
            check(m>0 && x && x[m]>x[0], ref);
            const double dx=(x[m]-x[0])/m;
            min_dx=min(min_dx,dx);
            n*=m; dv*=dx;
        }
        volume+=n*dv;
        auto read=[&](const char* name) {
            Var v(DBGetQuadvar(data.get(),(prefix+name).c_str()), DBFreeQuadvar);
            check(v && v->vals && v->vals[0] && v->datatype==DB_DOUBLE && v->nels==n && v->nvals==1 && v->centering==DB_ZONECENT,
                  "Bad field " + prefix + name);
            return v;
        };
        Var fields[]={read("rho_1"),read("rho_2"),read("rho_3"),read("rho_4"),read("rho_5"),
                      read("sx"),read("sy"),read("sz"),read("egas"),read("tau"),read("er"),
                      read("fx"),read("fy"),read("fz"),read("pot"),read("gx"),read("gy"),read("gz")};
        for (int j=0; j<n; ++j) {
            auto u=[&](int k){ return static_cast<double*>(fields[k]->vals[0])[j]; };
            bool finite=true;
            for (int k=0; k<int(size(fields)); ++k) finite &= isfinite(u(k));
            if (!finite) { ++nonfinite; continue; }
            const double a=u(0)+u(1), b=u(2)+u(3), vac=u(4), rho=a+u(2)+u(3)+vac;
            const double t=u(9), er=u(10);
            negative_species += min({u(0),u(1),u(2),u(3),vac}) < 0;
            if (rho<=0 || t<=0 || er<=0) { ++nonpositive; continue; }
            // Same ion plus electron count as mean_ion_weight, including filler.
            double particles=0;
            for (int k=0; k<5; ++k) particles+=u(k)*(charge[k]+1)/mass[k];
            const double mu=rho/particles;
            const double inv=1/rho, vx=u(5)*inv, vy=u(6)*inv, vz=u(7)*inv;
            const double eth=u(8)-.5*vx*vx*rho-.5*vy*vy*rho-.5*vz*vz*rho-cold(rho,A,B);
            const double heat=pow(t,5./3), f=hypot(u(11),u(12),u(13)), v=hypot(vx,vy,vz)/c;
            if (!(isfinite(mu) && mu>0 && isfinite(eth) && isfinite(heat) && isfinite(f) && isfinite(v)
                  && isfinite(heat/rho) && isfinite(eth/rho) && isfinite(f/(c*er)))) { ++nonfinite; continue; }
            primary_core+=u(0)*dv; primary_env+=u(1)*dv;
            donor_core+=u(2)*dv; donor_env+=u(3)*dv;
            for (auto s : {&all, a+b>vac ? &stellar : &filler})
                s->add(dv,a,b,vac,t,rho,u(8),eth,heat,er,f,v,eth<sw2*u(8),mu);
        }
    }
    const double box=2*real("xscale");
    check(abs(volume/(box*box*box)-1)<1.e-11, "Leaf volumes do not sum to domain volume");
    const bool valid= !nonfinite && !nonpositive && !negative_species && !all.unphysical_flux
                      && !all.superluminal && all.primary>0 && all.donor>0 && all.temp.lo>0;
    auto layers=[](const char* name, long double core, long double env) {
        const long double total=core+env;
        cout << ",\n  \"" << name << "_core_msun\": " << core/solar
             << ", \"" << name << "_envelope_msun\": " << env/solar
             << ", \"" << name << "_core_fraction\": ";
        if (total>0) cout << core/total; else cout << "null";
        cout << ", \"" << name << "_envelope_fraction\": ";
        if (total>0) cout << env/total; else cout << "null";
    };
    cout << setprecision(17) << boolalpha << "{\n  \"m1_admissible\": " << valid
         << ", \"positive_gas_energy\": " << (all.gas.lo > 0 && !nonfinite && !nonpositive)
         << ", \"composition\": \"" << (carbon ? "carbon" : "CO/He/CO/He/He") << "\""
         << ", \"leaves\": " << mesh->nblocks << ", \"min_dx_cm\": " << min_dx
         << ", \"steps\": " << number("step_count") << ", \"time_s\": " << real("cgs_time") << ", \"orbits\": " << real("rotational_time")
         << ", \"omega_s_inv\": " << real("omega") << ", \"dual_energy_sw2\": " << sw2
         << ",\n  \"nonfinite_cells\": " << nonfinite << ", \"nonpositive_rho_tau_er_cells\": " << nonpositive
         << ", \"negative_species_cells\": " << negative_species
         << ",\n  \"primary_msun\": " << all.primary/solar << ", \"donor_msun\": " << all.donor/solar;
    layers("primary",primary_core,primary_env);
    layers("donor",donor_core,donor_env);
    cout << ",\n  \"all\": "; all.print();
    cout << ",\n  \"stellar_majority\": "; stellar.print();
    cout << ",\n  \"filler_at_least_half\": "; filler.print();
    cout << "\n}\n";
    return valid ? 0 : 1;
} catch(exception const& e) { cerr << e.what() << '\n'; return 2; }

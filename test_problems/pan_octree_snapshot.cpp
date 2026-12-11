// Distributed under the Boost Software License, Version 1.0.
#include <silo.h>
#include "octotiger/unitiger/pan_nodes.hpp"
#include "octotiger/io/pan_fv_state.hpp"
#include "octotiger/unitiger/pan_dual_energy.hpp"
#ifdef PAN_TEST_CUDA
#include <cuda_runtime_api.h>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <set>

namespace fs=std::filesystem;
namespace {
using modal_ptr=std::unique_ptr<double[],decltype(&std::free)>;
using file_ptr=std::unique_ptr<DBfile,decltype(&DBClose)>;
void require(bool condition,const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
file_ptr open(const fs::path& path) {
    file_ptr file(DBOpen(path.c_str(),DB_UNKNOWN,DB_READ),DBClose);
    require(bool(file),"cannot open "+path.string());
    return file;
}
struct snapshot {
    std::map<std::string,fs::path> files;
    double drift=0;
    long double mass=0,gas=0,binding=0,mean_binding=0,outflow=0,mass_outflow=0,modal_mass=0;
    std::set<int> levels;
    double high_mode=0;
    int shared=0,cells=0,fv_common=0;
    bool dual=false;
    std::size_t tracer_nodes=0,tracer_means=0,nonpositive_raw_nodes=0,nonpositive_raw_means=0;
    double min_tau=std::numeric_limits<double>::infinity();
    double min_raw_internal=std::numeric_limits<double>::infinity();
    double fv_drift=0;
    double pmin=std::numeric_limits<double>::infinity(),pmax=-std::numeric_limits<double>::infinity();
    double time=0;
    double min_density=std::numeric_limits<double>::infinity();
    double min_internal=std::numeric_limits<double>::infinity();
};
namespace pan=octotiger::pan_dg;
using node_basis=std::array<std::array<double,pan::modes>,pan::nq*pan::nq*pan::nq>;

node_basis selected_nodes(DBfile* master) {
    int index=0;
    if (DBInqVarExists(master,"pan_nodes"))
        require(DBGetVarType(master,"pan_nodes")==DB_INT && DBGetVarLength(master,"pan_nodes")==1 &&
            DBReadVar(master,"pan_nodes",&index)==0 && index>=0 && index<=1,"invalid checkpoint node rule");
    const auto rule=static_cast<pan::node_rule>(index);
    node_basis table;
    for (int i=0;i<pan::nq;++i) for (int j=0;j<pan::nq;++j) for (int k=0;k<pan::nq;++k) {
        auto& row=table[(i*pan::nq+j)*pan::nq+k];
        for (int m=0;m<pan::modes;++m)
            row[m]=pan::basis(m,pan::node(i,rule),pan::node(j,rule),pan::node(k,rule));
    }
    return table;
}

pan::pan_fv_checkpoint read_subcells(DBfile* db,const std::string& dir,int cells,double gamma,double sw1) {
    pan::pan_fv_checkpoint out;
    pan::read_fv_state(db,dir.substr(0,dir.size()-1),cells,out);
    const int n=static_cast<int>(out.selected.size());
    for (int i=0;i<n;++i) {
        require(out.selected[i]>=0 && out.selected[i]<cells && (!i || out.selected[i-1]<out.selected[i]),
            "invalid FV cell ID");
        const auto* u=out.values.get()+i*out.width();
        for (int j=0;j<pan::subcells_per_cell;++j) {
            const int stride=pan::subcells_per_cell;
            const double rho=u[j],mx=u[stride+j],my=u[2*stride+j],mz=u[3*stride+j],energy=u[4*stride+j];
            const double kinetic=0.5*(mx*mx+my*my+mz*mz)/rho;
            const bool dual=out.field_count>pan::fields;
            const double tau=dual ? u[pan::fields*stride+j] : 0;
            const double thermal=dual ? pan::dual_internal_energy(energy,kinetic,tau,gamma,sw1) : energy-kinetic;
            require(rho>0 && thermal>0 && std::isfinite(thermal) && (!dual || tau>0),"nonpositive checkpoint subcell");
        }
    }
    return out;
}
void compare_subcells(snapshot& s,const pan::pan_fv_checkpoint& a,const pan::pan_fv_checkpoint& b) {
    std::size_t i=0,j=0;
    while (i<a.selected.size() && j<b.selected.size()) {
        if (a.selected[i]<b.selected[j]) { ++i; continue; }
        if (a.selected[i]>b.selected[j]) { ++j; continue; }
        for (int v=0;v<std::min(a.width(),b.width());++v)
            s.fv_drift=std::max(s.fv_drift,std::abs(a.values[i*a.width()+v]-b.values[j*b.width()+v]));
        ++s.fv_common;
        ++i; ++j;
    }
}

void check_nodes(snapshot& s,const double* coefficients,const double* tracer,int cells,const node_basis& table,
        double gamma,double sw1) {
    for (int c=0;c<cells;++c) {
        const auto field=[&](int f) { return coefficients[f*pan::modes*cells+c]; };
        const double kinetic=0.5*(field(1)*field(1)+field(2)*field(2)+field(3)*field(3))/field(0);
        const double raw=field(4)-kinetic;
        s.nonpositive_raw_means+=raw<=0;
        if (tracer) {
            require(tracer[c]>0 && std::isfinite(tracer[c]),"nonpositive checkpoint tracer mean");
            s.tracer_means+=pan::dual_uses_tau(field(4),kinetic,sw1);
        }
    }
    for (int c=0;c<cells;++c) for (const auto& row:table) {
        double state[pan::fields];
        for (int f=0;f<pan::fields;++f) {
            const auto* field=coefficients+(f*pan::modes)*cells+c;
            double value=field[0];
            for (int m=1;m<pan::modes;++m) value+=field[m*cells]*row[m];
            state[f]=value;
        }
        const double kinetic=0.5*(state[1]*state[1]+state[2]*state[2]+state[3]*state[3])/state[0];
        const double raw=state[4]-kinetic;
        double internal=raw;
        if (tracer) {
            double tau=tracer[c];
            for (int m=1;m<pan::modes;++m) tau+=tracer[m*cells+c]*row[m];
            require(tau>0 && std::isfinite(tau),"nonpositive checkpoint tracer at a reconstruction node");
            s.min_tau=std::min(s.min_tau,tau);
            s.tracer_nodes+=pan::dual_uses_tau(state[4],kinetic,sw1);
            internal=pan::dual_internal_energy(state[4],kinetic,tau,gamma,sw1);
        }
        s.nonpositive_raw_nodes+=raw<=0;
        s.min_raw_internal=std::min(s.min_raw_internal,raw);
        require(state[0]>0 && std::isfinite(raw) && internal>0 && std::isfinite(internal),"nonpositive checkpoint density or internal energy at a reconstruction node");
        s.min_density=std::min(s.min_density,state[0]);
        s.min_internal=std::min(s.min_internal,internal);
    }
}
auto read_modes(DBfile* file,const std::string& variable,int cells,int nfields=pan::fields) {
    require(DBGetVarType(file,variable.c_str())==DB_DOUBLE &&
        DBGetVarLength(file,variable.c_str())==pan::modes*nfields*cells,"missing P3 checkpoint coefficients for "+variable);
    auto* data=static_cast<double*>(DBGetVar(file,variable.c_str()));
    require(data!=nullptr,"cannot read P3 gas checkpoint");
    return modal_ptr(data,std::free);
}
snapshot read(const fs::path& path,bool positive,const snapshot* before=nullptr) {
    auto master=open(path);
    const auto basis=selected_nodes(master.get());
    std::unique_ptr<DBmultimesh,decltype(&DBFreeMultimesh)> mesh(DBGetMultimesh(master.get(),"quadmesh"),DBFreeMultimesh);
    require(mesh && mesh->nblocks>0,"empty Octo-Tiger checkpoint");
    auto unit=[&](const char* key) {
        double value;
        require(DBReadVar(master.get(),key,&value)==0 && value>0,"invalid checkpoint units");
        return value;
    };
    const double cm=unit("code_to_cm"), grams=unit("code_to_g"), seconds=unit("code_to_s");
    const double energy_unit=grams*cm*cm/(seconds*seconds);
    const bool dual=DBInqVarExists(master.get(),"pan_dg_tau_modes");
    const double gamma=dual ? unit("pan_dg_gamma") : 0;
    double sw1=0;
    if (dual) require(DBReadVar(master.get(),"dual_energy_sw1",&sw1)==0 && std::isfinite(sw1),
        "missing dual energy pressure switch");
    snapshot s;
    s.dual=dual;
    for (int block=0;block<mesh->nblocks;++block) {
        std::string reference=mesh->meshnames[block];
        const auto split=reference.find(':');
        require(split!=std::string::npos,"expected external leaf data");
        const auto data_path=path.parent_path()/reference.substr(0,split);
        auto file=open(data_path);
        const auto object=reference.substr(split+1), dir=object.substr(0,object.rfind('/')+1);
        std::unique_ptr<DBquadmesh,decltype(&DBFreeQuadmesh)> leaf(DBGetQuadmesh(file.get(),object.c_str()),DBFreeQuadmesh);
        require(leaf && leaf->ndims==3 && leaf->datatype==DB_DOUBLE,"invalid leaf geometry");
        const int n=leaf->dims[0]-1,cells=n*n*n;
        require(leaf->dims[1]==n+1 && leaf->dims[2]==n+1,"noncubic leaf");
        s.time=leaf->dtime/seconds;
        double volume=1;
        for (int d=0;d<3;++d) {
            const auto* x=static_cast<const double*>(leaf->coords[d]);
            volume*=(x[n]-x[0])/n;
        }
        require(volume>0,"nonpositive cell volume");
        // The eight-child refinement halves the width on every axis.
        s.levels.insert(std::ilogb(std::cbrt(volume)));
        require(s.files.emplace(dir,data_path).second,"duplicate checkpoint leaf");
        const auto name=dir+"pan_dg_state";
        const auto b=read_modes(file.get(),name,cells);
        const auto tau_name=dir+"pan_dg_tau";
        modal_ptr tau(nullptr,std::free);
        if (dual) tau=read_modes(file.get(),tau_name,cells,1);
        s.cells+=cells;
        pan::pan_fv_checkpoint sub;
        if (positive && dual) {
            std::unique_ptr<DBquadvar,decltype(&DBFreeQuadvar)> published(
                DBGetQuadvar(file.get(),(dir+"tau").c_str()),DBFreeQuadvar);
            require(published && published->nvals==1 && published->nels==cells && published->datatype==DB_DOUBLE,
                "invalid Silo entropy tracer");
            const auto* fv_tau=static_cast<const double*>(published->vals[0]);
            const double tau_unit=std::pow(grams/(seconds*seconds*cm),1./gamma);
            for (int c=0;c<cells;++c) {
                const int silo=(c%n*n+c/n%n)*n+c/(n*n);
                require(std::abs(fv_tau[silo]-tau[c]*tau_unit)<=16*std::numeric_limits<double>::epsilon()*std::abs(fv_tau[silo]),
                    "Silo entropy tracer differs from the modal mean");
            }
        }
        if (positive) {
            check_nodes(s,b.get(),tau.get(),cells,basis,gamma,sw1);
            sub=read_subcells(file.get(),dir,cells,gamma,sw1);
        }
        for (int i=0;i<100*cells;++i) {
            require(std::isfinite(b[i]),"nonfinite modal coefficient");
            if ((i/cells)%20) s.high_mode=std::max(s.high_mode,std::abs(b[i]));
        }
        for (int c=0;c<cells;++c) s.modal_mass+=b[c]*volume/(cm*cm*cm);
        if (before && before->files.count(dir)) {
            auto previous=open(before->files.at(dir));
            const auto a=read_modes(previous.get(),name,cells);
            if (!sub.selected.empty()) compare_subcells(s,read_subcells(previous.get(),dir,cells,gamma,sw1),sub);
            if (tau && DBInqVarExists(previous.get(),tau_name.c_str())) {
                const auto old=read_modes(previous.get(),tau_name,cells,1);
                for (int i=0;i<pan::modes*cells;++i) s.drift=std::max(s.drift,std::abs(tau[i]-old[i]));
            }
            ++s.shared;
            for (int i=0;i<100*cells;++i) s.drift=std::max(s.drift,std::abs(b[i]-a[i]));
        }
        // Octo-Tiger stores cumulative outflows in code units.
        double escaped;
        require(DBReadVar(file.get(),(dir+"egas_outflow").c_str(),&escaped)==0 && std::isfinite(escaped),
            "missing or nonfinite cumulative boundary energy");
        s.outflow+=escaped;
        require(DBReadVar(file.get(),(dir+"rho_1_outflow").c_str(),&escaped)==0 && std::isfinite(escaped),
            "missing or nonfinite cumulative boundary mass");
        s.mass_outflow+=escaped;
        // Integrate the published Silo fields, independent of the RK diagnostics.
        const std::string names[]={"rho_1","egas","pot","phi"};
        std::unique_ptr<DBquadvar,decltype(&DBFreeQuadvar)> density(nullptr,DBFreeQuadvar);
        for (int f=0;f<4;++f) {
            std::unique_ptr<DBquadvar,decltype(&DBFreeQuadvar)> var(
                DBGetQuadvar(file.get(),(dir+names[f]).c_str()),DBFreeQuadvar);
            require(var && var->datatype==DB_DOUBLE && var->nels==cells &&
                var->nvals==1,"missing or invalid "+names[f]);
            auto* a=static_cast<double*>(var->vals[0]);
            long double sum=0;
            for (int i=0;i<cells;++i) {
                require(std::isfinite(a[i]),"nonfinite "+names[f]);
                sum+=f==3 ? a[i]*static_cast<const double*>(density->vals[0])[i] : a[i];
                if (f==1) {
                    s.pmin=std::min(s.pmin,a[i]*cm*cm*cm/energy_unit);
                    s.pmax=std::max(s.pmax,a[i]*cm*cm*cm/energy_unit);
                }
            }
            if (f==0) {s.mass+=sum*volume/grams;density=std::move(var);}
            if (f==1) s.gas+=sum*volume/energy_unit;
            // pot checkpoints the modal contraction <rho phi> from the LDG solve.
            if (f==2) s.binding+=0.5L*sum*volume/energy_unit;
            if (f==3) s.mean_binding+=0.5L*sum*volume/energy_unit;
        }
    }
    return s;
}
}
int main(int argc,char** argv) {
#ifdef PAN_TEST_CUDA
    if (argc==2 && std::string(argv[1])=="--has-cuda") {
        int count=0;
        const auto status=cudaGetDeviceCount(&count);
        if (status==cudaErrorNoDevice || status==cudaErrorInsufficientDriver ||
                (status==cudaSuccess && count==0)) return 77;
        if (status!=cudaSuccess) { std::cerr<<cudaGetErrorString(status)<<'\n'; return 1; }
        return 0;
    }
#endif
    const bool positive=argc==4 && std::string(argv[3])=="--check-nodes";
    if (argc!=3 && !positive) return 2;
    try {
        const auto before=read(argv[1],positive), after=read(argv[2],positive,&before);
        if (positive) std::cout<<std::setprecision(17)<<"min_node_density="<<after.min_density
            <<" raw_nonpositive_means="<<after.nonpositive_raw_means<<" raw_nonpositive_nodes="<<after.nonpositive_raw_nodes
            <<" min_raw_node_internal="<<after.min_raw_internal
            <<" min_node_internal="<<after.min_internal<<' ';
        if (positive && after.dual) std::cout<<"tracer_nodes="<<after.tracer_nodes
            <<" tracer_means="<<after.tracer_means<<" min_node_tau="<<after.min_tau<<' ';
        std::cout<<std::setprecision(17)<<"time="<<after.time<<" initial_time="<<before.time
            <<" initial_leaves="<<before.files.size()<<" leaves="<<after.files.size()
            <<" initial_levels="<<before.levels.size()<<" levels="<<after.levels.size()
            <<" cells="<<after.cells<<" fv_common="<<after.fv_common<<" fv_drift="<<after.fv_drift
            <<" common_leaves="<<after.shared<<" max_high_mode="<<after.high_mode
            <<" mass_outflow_change="<<after.mass_outflow-before.mass_outflow
            <<" modal_mass_error="<<after.modal_mass-after.mass
            <<" binding_correction="<<before.binding-before.mean_binding
            <<" modal_drift="<<after.drift<<" egas_range="<<before.pmax-before.pmin
            <<" mass="<<after.mass<<" mass_change="<<after.mass-before.mass
            <<" gas="<<after.gas<<" binding="<<after.binding<<" gas_change="<<after.gas-before.gas
            <<" energy_plus_outflow_change="<<(after.gas-before.gas)+(after.binding-before.binding)+(after.outflow-before.outflow)
            <<" outflow_change="<<after.outflow-before.outflow<<" binding_change="<<after.binding-before.binding<<'\n';
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}

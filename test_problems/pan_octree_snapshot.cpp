// Distributed under the Boost Software License, Version 1.0.
#include <silo.h>
#ifdef PAN_TEST_CUDA
#include <cuda_runtime_api.h>
#endif
#include <algorithm>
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
    int shared=0;
    double pmin=std::numeric_limits<double>::infinity(),pmax=-std::numeric_limits<double>::infinity();
    double time=0;
};
auto read_modes(DBfile* file,const std::string& variable,int cells) {
    require(DBGetVarType(file,variable.c_str())==DB_DOUBLE &&
        DBGetVarLength(file,variable.c_str())==100*cells,"missing P3 gas checkpoint");
    auto* data=static_cast<double*>(DBGetVar(file,variable.c_str()));
    require(data!=nullptr,"cannot read P3 gas checkpoint");
    return std::unique_ptr<double[],decltype(&std::free)>(data,std::free);
}
snapshot read(const fs::path& path,const snapshot* before=nullptr) {
    auto master=open(path);
    std::unique_ptr<DBmultimesh,decltype(&DBFreeMultimesh)> mesh(DBGetMultimesh(master.get(),"quadmesh"),DBFreeMultimesh);
    require(mesh && mesh->nblocks>0,"empty Octo-Tiger checkpoint");
    auto unit=[&](const char* key) {
        double value;
        require(DBReadVar(master.get(),key,&value)==0 && value>0,"invalid checkpoint units");
        return value;
    };
    const double cm=unit("code_to_cm"), grams=unit("code_to_g"), seconds=unit("code_to_s");
    const double energy_unit=grams*cm*cm/(seconds*seconds);
    snapshot s;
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
        for (int i=0;i<100*cells;++i) {
            require(std::isfinite(b[i]),"nonfinite modal coefficient");
            if ((i/cells)%20) s.high_mode=std::max(s.high_mode,std::abs(b[i]));
        }
        for (int c=0;c<cells;++c) s.modal_mass+=b[c]*volume/(cm*cm*cm);
        if (before && before->files.count(dir)) {
            auto previous=open(before->files.at(dir));
            const auto a=read_modes(previous.get(),name,cells);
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
    if (argc!=3) return 2;
    try {
        const auto before=read(argv[1]), after=read(argv[2],&before);
        std::cout<<std::setprecision(17)<<"time="<<after.time<<" initial_time="<<before.time
            <<" initial_leaves="<<before.files.size()<<" leaves="<<after.files.size()
            <<" initial_levels="<<before.levels.size()<<" levels="<<after.levels.size()
            <<" common_leaves="<<after.shared<<" max_high_mode="<<after.high_mode
            <<" mass_outflow_change="<<after.mass_outflow-before.mass_outflow
            <<" modal_mass_error="<<after.modal_mass-after.mass
            <<" binding_correction="<<before.binding-before.mean_binding
            <<" modal_drift="<<after.drift<<" egas_range="<<before.pmax-before.pmin
            <<" mass="<<after.mass<<" mass_change="<<after.mass-before.mass
            <<" gas="<<after.gas<<" binding="<<after.binding<<" gas_change="<<after.gas-before.gas
            <<" outflow_change="<<after.outflow-before.outflow<<" binding_change="<<after.binding-before.binding<<'\n';
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}

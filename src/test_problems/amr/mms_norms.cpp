// Distributed under the Boost Software License, Version 1.0.
#include <hpx/config/compiler_specific.hpp>
#if !defined(HPX_COMPUTE_DEVICE_CODE)
#include "octotiger/node_registry.hpp"
#include "octotiger/physcon.hpp"
#include "octotiger/unitiger/eos_thermo.hpp"
#include "octotiger/test_problems/amr/mms.hpp"
#include "octotiger/test_problems/amr/mms_norms.hpp"
#include "unitiger_revision.hpp"

#include <hpx/include/actions.hpp>
#include <hpx/include/async.hpp>
#include <bitset>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>

namespace amr_mms {
namespace {
struct measurements {
    norm_region global,fine_strip,coarse_strip;
    // Legacy L1/L2/Linf files include all fifteen conserved fields.
    std::array<norm_moments,15> all_fields;
    std::vector<std::uint64_t> leaf_counts;
    std::uint64_t fine_faces=0,coarse_faces=0;
    double min_density=std::numeric_limits<double>::infinity();
    double min_internal=std::numeric_limits<double>::infinity();

    double min_nonideal_pressure_fraction=std::numeric_limits<double>::infinity();
    double max_nonideal_pressure_fraction=0.0;

    measurements() : leaf_counts(opts().max_level+1,0) {}
    void merge(const measurements& other) {
        global.merge(other.global);
        fine_strip.merge(other.fine_strip);
        coarse_strip.merge(other.coarse_strip);
        for (unsigned f=0;f<all_fields.size();++f) all_fields[f].merge(other.all_fields[f]);
        for (unsigned l=0;l<leaf_counts.size();++l) leaf_counts[l]+=other.leaf_counts.at(l);
        fine_faces+=other.fine_faces;
        coarse_faces+=other.coarse_faces;
        min_density=std::min(min_density,other.min_density);
        min_internal=std::min(min_internal,other.min_internal);
        min_nonideal_pressure_fraction=std::min(min_nonideal_pressure_fraction,other.min_nonideal_pressure_fraction);
        max_nonideal_pressure_fraction=std::max(max_nonideal_pressure_fraction,other.max_nonideal_pressure_fraction);
    }
    template<class Archive> void serialize(Archive& ar,unsigned) {
        ar & global & fine_strip & coarse_strip & all_fields & leaf_counts & fine_faces & coarse_faces
            & min_density & min_internal & min_nonideal_pressure_fraction & max_nonideal_pressure_fraction;
    }
};

unsigned boundary_faces(int i,int j,int k) {
    return unsigned(i==0) | (unsigned(i==INX-1)<<1) | (unsigned(j==0)<<2) |
        (unsigned(j==INX-1)<<3) | (unsigned(k==0)<<4) | (unsigned(k==INX-1)<<5);
}

void measure_leaf(measurements& m,int level,double time,node_server& leaf) {
    if (leaf.get_time()!=time) throw std::logic_error("MMS leaf and root final times differ");
    const auto [fine,coarse]=leaf.coarse_fine_face_masks();
    ++m.leaf_counts.at(level);
    m.fine_faces+=std::bitset<6>(fine).count();
    m.coarse_faces+=std::bitset<6>(coarse).count();

    grid& g=leaf.get_hydro_grid();
    const double h=g.get_dx(), dv=h*h*h;
    const int bw=g.ghost_width();
    const auto& x=g.get_X();
    const auto exact=sample(h,time);
    const bool write_analytic=!opts().disable_output;
    for (int i=0;i<INX;++i) for (int j=0;j<INX;++j) for (int k=0;k<INX;++k) {
        const int c=g.hydro_index(i+bw,j+bw,k+bw);
        const int e=exact->index(x[0][c],x[1][c],x[2][c]);
        std::array<double,6> difference,reference;
        const double rho=g.get_field(rho_i)[c];
        double momentum2=0.0, error2=0.0, exact2=0.0;
        for (int d=0;d<3;++d) {
            const double s=g.get_field(sx_i+d)[c], s0=exact->field(sx_i+d)[e];
            const double ds=s-s0;
            momentum2+=s*s;
            error2+=ds*ds;
            exact2+=s0*s0;
            difference[2+d]=std::abs(ds);
            reference[2+d]=std::abs(s0);
        }
        if (!(rho>0.0) || !std::isfinite(rho))
            throw std::runtime_error("MMS has a nonpositive or nonfinite density");
        const double energy=g.get_field(egas_i)[c];
        const double internal=energy-0.5*momentum2/rho;
        if (!(internal>0.0) || !std::isfinite(internal))
            throw std::runtime_error("MMS has a nonpositive or nonfinite internal energy");
        m.min_density=std::min(m.min_density,rho);
        m.min_internal=std::min(m.min_internal,internal);
        if (opts().eos!=IDEAL) {
            double pgas,pother;
            if (opts().eos==WD) {
                const auto cold=unitiger_eos::cold_curve<physics<NDIM>>(rho);
                pgas=(grid::get_fgamma()-1)*(internal-cold.e);
                pother=cold.p;
            } else {
                const double t=g.get_field(tau_i)[c], t2=t*t;
                double n=0;
                for (int s=0; s<opts().n_species; ++s)
                    n+=g.get_field(spc_i+s)[c]/physics<NDIM>::mu_[s];
                pgas=physics<NDIM>::IPR_IC_*n*t;
                pother=physics<NDIM>::IPR_RC_/3*t2*t2;
            }
            const double fraction=pother/(pother+pgas);
            if (!(pgas>0 && pother>0 && std::isfinite(pgas+pother)))
                throw std::runtime_error("MMS requires two finite positive pressure contributions");
            m.min_nonideal_pressure_fraction=std::min(m.min_nonideal_pressure_fraction,fraction);
            m.max_nonideal_pressure_fraction=std::max(m.max_nonideal_pressure_fraction,fraction);
        }
        difference[0]=std::abs(rho-exact->field(rho_i)[e]);
        difference[1]=std::sqrt(error2);
        difference[5]=std::abs(energy-exact->field(egas_i)[e]);
        reference[0]=std::abs(exact->field(rho_i)[e]);
        reference[1]=std::sqrt(exact2);
        reference[5]=std::abs(exact->field(egas_i)[e]);
        m.global.add(difference,reference,dv);
        const unsigned face=boundary_faces(i,j,k);
        if (fine&face) m.fine_strip.add(difference,reference,dv);
        if (coarse&face) m.coarse_strip.add(difference,reference,dv);
        for (unsigned f=0;f<m.all_fields.size();++f) {
            const double value=exact->field(f)[e];
            const double delta=std::abs(g.get_field(f)[c]-value);
            if (!std::isfinite(delta)) throw std::runtime_error("Nonfinite MMS conserved-field error");
            m.all_fields[f].add(delta,dv);
            if (write_analytic) g.get_field(f)[c]=value;
        }
    }
}

measurements measure_locality(double time) {
    measurements result;
    if (opts().n_fields!=int(result.all_fields.size()))
        throw std::logic_error("AMR MMS requires fifteen conserved fields");
    // Registry entries are owned by this locality. Only the finished totals
    // leave the rank, regardless of its block count and distribution.
    for (auto it=node_registry::begin();it!=node_registry::end();++it) {
        const auto node=it->second.get_ptr().get();
        if (!node->refined()) measure_leaf(result,it->first.level(),time,*node);
    }
    return result;
}

void validate_mesh(const measurements& m) {
    const int base=opts().min_level, top=opts().max_level;
    const bool graded=base!=top;
    std::uint64_t leaves=0;
    const auto base_blocks=static_cast<std::uint64_t>(std::ldexp(1.0,3*base));
    for (int l=0;l<=top;++l) {
        const std::uint64_t expected=l==base ? (graded ? base_blocks/2 : base_blocks) :
            l==top ? 4*base_blocks : 0;
        if (m.leaf_counts[l]!=expected)
            throw std::runtime_error("MMS leaf counts do not match the requested static mesh");
        leaves+=expected;
    }
    const auto coarse_faces=graded ? std::uint64_t(std::ldexp(1.0,2*base)) : 0;
    const double fine_h=std::ldexp(1.0/INX,-top);
    // Counts and face coverage are exact. A non-dyadic cell volume has
    // roundoff in every addition, bounded by the number of contributing cells.
    const auto volume_matches=[](const norm_region& region,double expected) {
        if (expected==0.0) return region.volume==0.0;
        const double tolerance=4.0*std::numeric_limits<double>::epsilon()*
            double(region.cells)*expected;
        return std::abs(region.volume-expected)<=tolerance;
    };
    if (!volume_matches(m.global,1.0) || m.global.cells!=leaves*INX*INX*INX ||
        m.coarse_faces!=coarse_faces || m.fine_faces!=4*coarse_faces ||
        m.fine_strip.cells!=m.fine_faces*INX*INX || m.coarse_strip.cells!=m.coarse_faces*INX*INX ||
        !volume_matches(m.fine_strip,graded ? fine_h : 0.0) ||
        !volume_matches(m.coarse_strip,graded ? 2*fine_h : 0.0))
        throw std::runtime_error("MMS measured leaf volume or refinement-interface geometry is incorrect");
}

void write_region(std::ostream& out,const norm_region& r) {
    if (!r.cells) { out<<"null"; return; }
    static constexpr const char* names[]={"density","momentum","momentum_x","momentum_y","momentum_z","gas_energy"};
    out<<"{\"cells\":"<<r.cells<<",\"volume\":"<<r.volume;
    for (unsigned q=0;q<r.error.size();++q) {
        const auto a=r.error[q].norms(r.volume), ref=r.reference[q].norms(r.volume);
        out<<",\""<<names[q]<<"\":{\"absolute\":["<<a[0]<<','<<a[1]<<','<<a[2]<<"],\"relative\":[";
        for (int i=0;i<3;++i) {
            if (i) out<<',';
            if (ref[i]>0.0) out<<a[i]/ref[i];
            else out<<"null";
        }
        out<<"]}";
    }
    out<<'}';
}

void write_report(const measurements& m,double time,long long steps) {
    const std::filesystem::path file=std::filesystem::path(opts().data_dir)/"production-mms.json";
    auto temporary=file;
    temporary+=".tmp";
    try {
        std::ofstream out;
        out.exceptions(std::ios::failbit|std::ios::badbit);
        out.open(temporary);
        out<<std::setprecision(17);
        out<<"{\n\"revision\":"<<std::quoted(UNITIGER_GIT_REVISION)
           <<",\"eos\":"<<std::quoted(to_string(opts().eos));
        if (opts().eos==WD) {
            out<<",\"cold_a\":"<<physcon().A<<",\"cold_b\":"<<physcon().B;
        } else if (opts().eos==IPR) {
            out<<",\"gas_constant\":"<<physcon().kb/physcon().mh
               <<",\"radiation_constant\":"<<4*physcon().sigma/physcon().c<<",\"inverse_mu\":[";
            for (int s=0; s<opts().n_species; ++s) {
                if (s) out<<',';
                out<<(opts().atomic_number[s]+1.0)/opts().atomic_mass[s];
            }
            out<<']';
        }
        if (opts().eos!=IDEAL)
            out<<",\"nonideal_pressure_fraction\":["<<m.min_nonideal_pressure_fraction
               <<','<<m.max_nonideal_pressure_fraction<<']';
        out<<",\"problem\":\"amr_mms\",\"reconstruct\":"<<std::quoted(opts().hydro_reconstruction)
           <<",\"riemann\":"<<std::quoted(opts().hydro_riemann=="auto" ? std::string(opts().hydro_reconstruction=="legacy" ? "legacy" : "hllc") : opts().hydro_riemann)
           <<",\"time_integrator\":"<<std::quoted(unitiger_time::name(rk_method(opts().time_integrator)))
           <<",\"time\":"<<time<<",\"target_time\":"<<opts().stop_time<<",\"steps\":"<<steps
           <<",\"cfl\":"<<opts().cfl<<",\"block_size\":"<<INX
           <<",\"min_leaf_level\":"<<opts().min_level<<",\"max_leaf_level\":"<<opts().max_level
           <<",\"coarse_interface_faces\":"<<m.coarse_faces<<",\"fine_interface_faces\":"<<m.fine_faces
           <<",\"min_density\":"<<m.min_density<<",\"min_internal_energy\":"<<m.min_internal
           <<",\"leaf_counts\":{";
        bool first=true;
        for (unsigned l=0;l<m.leaf_counts.size();++l) if (m.leaf_counts[l]) {
            if (!first) out<<',';
            out<<'"'<<l<<"\":"<<m.leaf_counts[l];
            first=false;
        }
        out<<"},\n\"norm_order\":[\"L1\",\"L2\",\"Linf\"],"
           <<"\"normalization\":\"volume mean absolute error, volume RMS error, maximum absolute error. Each relative norm divides by the exact field norm on the same region\","
           <<"\"interface_strip_definition\":\"one fine-cell width on each side of the refinement face. Coarse-cell average errors carry half-cell volume\","
           <<"\n\"regions\":{\"global\":";
        write_region(out,m.global);
        out<<",\n\"interface_fine\":"; write_region(out,m.fine_strip);
        out<<",\n\"interface_coarse\":"; write_region(out,m.coarse_strip);
        auto strip=m.fine_strip;
        strip.merge(m.coarse_strip,0.5);
        out<<",\n\"interface_strip\":"; write_region(out,strip);
        out<<"}}\n";
        out.close();
        std::filesystem::rename(temporary,file);
    } catch (const std::exception& e) {
        std::error_code ignored;
        std::filesystem::remove(temporary,ignored);
        throw std::runtime_error("Cannot publish "+file.string()+": "+e.what());
    }
}
} // namespace
} // namespace amr_mms

HPX_PLAIN_ACTION(amr_mms::measure_locality,amr_mms_measure_action);

namespace amr_mms {
analytic_t compare_hierarchy(double time,long long steps) {
    std::vector<hpx::future<measurements>> futures;
    for (const auto& rank : options::all_localities)
        futures.push_back(hpx::async<amr_mms_measure_action>(rank,time));
    measurements m;
    for (auto& f : futures) m.merge(f.get());
    validate_mesh(m);
    write_report(m,time,steps);
    analytic_t old_format(opts().n_fields);
    for (unsigned f=0;f<m.all_fields.size();++f) {
        old_format.l1[f]=m.all_fields[f].l1;
        old_format.l2[f]=m.all_fields[f].squared_l2;
        old_format.linf[f]=m.all_fields[f].linf;
    }
    return old_format;
}
} // namespace amr_mms
#endif

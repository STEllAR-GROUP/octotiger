// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/gravity/pan_octree.hpp"
#include "octotiger/gravity/pan_projection.hpp"
#include "octotiger/test_problems/polytropic_star.hpp"
#include "octotiger/gravity/pan_exchange.hpp"
#include "octotiger/gravity/pan_isolated_boundary.hpp"
#include "octotiger/gravity/pan_ldg_octree.hpp"
#include "octotiger/gravity/pan_octree_oe.hpp"
#include "octotiger/gravity/pan_potential.hpp"
#include "octotiger/grid.hpp"
#include "octotiger/physcon.hpp"
#include "octotiger/problem.hpp"
#include "octotiger/unitiger/pan_dg.hpp"
#include "octotiger/unitiger/pan_periodic_time.hpp"
#include "octotiger/unitiger/pan_nodes.hpp"
#include "octotiger/unitiger/pan_dual_energy.hpp"
#include "octotiger/unitiger/pan_dg_gravity.hpp"
#include "octotiger/unitiger/pan_dg_octree_rhs.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <string>

namespace octotiger::pan_dg {
namespace {
constexpr int cells=INX*INX*INX, count=modes*cells, points=nq*nq*nq;
constexpr double four_pi=12.56637061435917295385;
using field=std::unique_ptr<double[]>;

struct time_fields {
    field base,stage,rhs;
    std::array<field,3> extra;
    std::size_t length=0;
    void resize(std::size_t size,time_integrator method,bool evolving) {
        if (size==length) return;
        length=size;
        const int registers=evolving ? (method==time_integrator::ader ? 3 : int(rk_needs_partial(method))) : 0;
        base=size ? allocate_field(size) : field{};
        stage=size ? allocate_field(size) : field{};
        rhs=size ? allocate_field(size) : field{};
        for (int i=0;i<3;++i) extra[i]=size && i<registers ? allocate_field(size) : field{};
    }
    field& time_state(int slot) { return slot<0 ? base : slot==0 ? stage : extra[slot-1]; }
    void rk(int slot,rk_stage rule,double dt) {
        const rk_update update{base.get(),time_state(slot).get(),rhs.get(),stage.get(),extra[0].get(),rule,dt};
        for (std::size_t i=0;i<length;++i) update(i);
    }
    void ader(ader4::operation op,double dt) {
        const ader_update update{base.get(),rhs.get(),{stage.get(),extra[0].get(),extra[1].get(),extra[2].get()},op,dt};
        for (std::size_t i=0;i<length;++i) update(i);
    }
};
struct subcell_block {
    subcell_layout layout;
    time_fields u;
    field gas;
    int state_fields=fields;
    int width() const { return state_fields*subcells_per_cell; }

    bool initialize(double* modal,const double* gas_modal,const double* ref_rho,const double* ref_energy,
            double gamma,time_integrator method,bool forced,node_rule nodes,const pan_fv_checkpoint* saved) {
        auto old_selected=std::move(layout.selected);
        layout.choose(modal,gas_modal,ref_rho,ref_energy,cells,gamma,forced);
        if (old_selected==layout.selected && (!saved || saved->selected.empty())) return false;
        // Keep the evolution on the FV grid while a cell remains troubled
        // (Dumbser et al., JCP 278, 2014, doi:10.1016/j.jcp.2014.08.009).
        // Only newly troubled cells are projected. Keep old data
        // until the last overlapping cell has been copied.
        auto old=std::move(u.base);
        const double* previous=old.get();
        const auto& prior_selection=saved ? saved->selected : old_selected;
        if (saved) previous=saved->values.get();
        std::array<int,cells> old_index;
        if (previous) {
            old_index.fill(-1);
            for (std::size_t i=0;i<prior_selection.size();++i) old_index[prior_selection[i]]=int(i);
        }
        const auto n=layout.selected.size()*subcells_per_cell;
        if (state_fields*n!=u.length) {
            u.resize(state_fields*n,method,true);
            gas=n ? allocate_field(n) : field{};
        } else if (n) u.base=allocate_field(state_fields*n);
        bool remapped=subcell_initialize(modal,gas_modal,cells,layout,gamma,u.base.get(),
            previous ? old_index.data() : nullptr,state_fields>fields);
        for (std::size_t i=0;i<layout.selected.size() && previous;++i) {
            const int c=layout.selected[i],prior=old_index[c];
            if (prior<0) continue;
            double* cell=u.base.get()+i*width();
            const int prior_fields=saved ? saved->field_count : state_fields;
            const int prior_width=prior_fields*subcells_per_cell;
            std::copy_n(previous+prior*prior_width,std::min(width(),prior_width),cell);
            if (prior_fields<state_fields)
                subcell_project(modal+fields*count+c,cells,cell+fields*subcells_per_cell);
            if (saved) {
                // The checkpoint stores physical gas energy. Restore the
                // current LDG energy convention, including any mesh remap.
                double correction[modes];
                auto* energy=cell+4*subcells_per_cell;
                for (int m=0;m<modes;++m)
                    correction[m]=modal[4*count+m*cells+c]-gas_modal[m*cells+c];
                correction[0]+=gas_modal[c]-subcell_mean(energy);
                for (int j=0;j<subcells_per_cell;++j) energy[j]+=subcell_average(correction,1,j);
            }
            const double theta=subcell_limit_density(cell);
            if (theta<0) throw std::domain_error("Inadmissible retained Pan FV mean density");
            remapped|=theta<1;
            if (state_fields>fields) {
                const double tau_theta=subcell_limit_density(cell+fields*subcells_per_cell);
                if (tau_theta<0) throw std::domain_error("Inadmissible retained Pan FV entropy tracer");
                remapped|=tau_theta<1;
            }
        }
        if (remapped) {
            subcell_restore(layout,u.base.get(),modal,cells,state_fields,state_fields);
            for (int c:layout.selected) {
                limit_density_cell(modal+c,cells,nodes);
                if (state_fields>fields) limit_density_cell(modal+fields*count+c,cells,nodes);
            }
        }
        return remapped;
    }

    void recover(double* modal,double* gas_modal,int slot,double gamma,node_rule nodes) {
        auto* compact=u.time_state(slot).get();
        subcell_thermal(layout,modal+4*count,gas_modal,cells,compact,gas.get(),state_fields);
        if (state_fields>fields) return;
        for (std::size_t id=0;id<layout.selected.size();++id) {
            const int c=layout.selected[id];
            auto* cell=compact+id*width();
            auto* thermal=gas.get()+id*subcells_per_cell;
            const double theta=subcell_limit_thermal(cell,thermal,gamma);
            if (theta<0) throw std::domain_error("Inadmissible Pan FV mean internal energy");
            if (theta==1) continue;
            // Carry the compact correction over to its P3 readout. The
            // restricted gas and total energies retain their binding offset.
            double old[modes];
            for (int m=0;m<modes;++m) old[m]=modal[4*count+m*cells+c];
            for (int f=1;f<fields;++f)
                subcell_reconstruct(cell+f*subcells_per_cell,modal+f*count+c,cells);
            for (int m=0;m<modes;++m) gas_modal[m*cells+c]+=modal[4*count+m*cells+c]-old[m];
            limit_thermal_cell(modal+c,gas_modal+c,cells,gamma,nodes);
        }
    }
    void store(pan_fv_checkpoint& saved) {
        for (std::size_t id=0;id<layout.selected.size();++id)
            std::copy_n(gas.get()+id*subcells_per_cell,subcells_per_cell,
                u.base.get()+(id*state_fields+4)*subcells_per_cell);
        saved.field_count=state_fields;
        saved.selected=std::move(layout.selected);
        saved.values=std::move(u.base);
    }
    subcell_view view(int slot) {
        return {layout.index.data(),layout.selected.data(),int(layout.selected.size()),
            u.time_state(slot).get(),gas.get(),u.rhs.get(),
            layout.reference_scale.empty() ? nullptr : layout.reference_scale.data()};
    }
};
// Local temporaries last for one batch, and only exist on uncovered leaves.
// The native grid owns the persistent, checkpointed gas modes.
struct leaf: time_fields {
    field gas=allocate_field(count);
    field density_eq;
    field pressure_eq, phi_eq, g_eq;
    field phi=allocate_field(count), gradient=allocate_field(3*count), delta;
    field dot=allocate_field(count), grad_dot=allocate_field(3*count);
    field energy_eq,thermal_eq;
    std::unique_ptr<subcell_block> fv;
    std::array<field,6> wall;
    std::array<double,fields> partial_flux;
    double wall_flux=0,step_outflow=0,outflow=0;
    std::array<double,4> hydro_flux{},step_hydro{},hydro_out{};
};

// A reference solve depends on the distributed mesh, the modal density and
// the physical Poisson parameters. Cache only its inputs needed for an exact
// comparison and the outputs consumed by subsequent batches.
struct cached_reference {
    struct block {
        field density, potential, gradient;
        std::array<field,6> wall;
    };
    std::vector<block> local;
    std::vector<multigrid::mesh_block> mesh;
    std::vector<std::array<int,3>> coords;
    std::vector<int> levels;
    int level=0, degree=0;
    double radius=0, G4=0;
    bool supplied=false, cuda=false, ready=false;
    multigrid::solve_result result{};
};

// MPI invokes the delete callback when the communicator is released. A
// duplicate communicator starts fresh, independent of rank reordering.
cached_reference& communicator_reference(MPI_Comm comm) {
    static const int key=[] {
        int value;
        const auto destroy=[](MPI_Comm,int,void* attribute,void*) -> int {
            delete static_cast<cached_reference*>(attribute);
            return MPI_SUCCESS;
        };
        if (MPI_Comm_create_keyval(MPI_COMM_NULL_COPY_FN,destroy,&value,nullptr)!=MPI_SUCCESS)
            throw std::runtime_error("Could not create the Pan reference cache key");
        return value;
    }();
    cached_reference* saved=nullptr;
    int found=0;
    if (MPI_Comm_get_attr(comm,key,&saved,&found)!=MPI_SUCCESS)
        throw std::runtime_error("Could not read the Pan reference cache");
    if (!found) {
        auto entry=std::make_unique<cached_reference>();
        if (MPI_Comm_set_attr(comm,key,entry.get())!=MPI_SUCCESS)
            throw std::runtime_error("Could not attach the Pan reference cache");
        saved=entry.release();
    }
    return *saved;
}

struct quadrature {
    double basis_value[points][modes], project[points][modes];
    constexpr quadrature() : basis_value{},project{} {
        for (int q=0;q<points;++q) {
            const int i=q/(nq*nq),j=q/nq%nq,k=q%nq;
            for (int m=0;m<modes;++m) {
                const double b=basis(m,node(i),node(j),node(k));
                basis_value[q][m]=b;
                project[q][m]=0.125*weight(i)*weight(j)*weight(k)*b*inv_mass(m);
            }
        }
    }
};
constexpr quadrature quad{};

void project_initial(grid& block,leaf& l,double* state,bool reference,bool perturbed,double gamma,
        double radius,const test_problems::polytropic_star* model,bool* density_matches=nullptr) {
    const bool dual=opts().use_pan_dual_energy();
    const auto origin=block.get_xmin();
    const double dx=block.get_dx();
    auto save_density=[&](int i,double rho) {
        if (density_matches && *density_matches && rho!=l.density_eq[i]) *density_matches=false;
        l.density_eq[i]=rho;
    };
    if (model) {
        const double energy_unit=grid::convert_hydro_units(egas_i);
        const double density_unit=grid::convert_hydro_units(spc_i);
        const std::array<double,3> center{opts().star_xcenter,opts().star_ycenter,opts().star_zcenter};
        for (int c=0;c<cells;++c) {
            const int i=c/(INX*INX),j=c/INX%INX,k=c%INX;
            const std::array<double,3> x{origin[0]+(i+0.5)*dx-center[0],
                origin[1]+(j+0.5)*dx-center[1],origin[2]+(k+0.5)*dx-center[2]};
            const auto means=model->cell_average(x[0],x[1],x[2],dx);
            // Reproduce the native Silo conversion used to store the legacy
            // averages. Reconstruct the same reference after any restart.
            const double ref_rho=(means.density*density_unit)/density_unit;
            const double ref_gas=(means.energy*energy_unit)/energy_unit;
            const int h=hindex(i+H_BW,j+H_BW,k+H_BW);
            const bool imported=!block.pan_state() && !opts().restart_filename.empty();
            const double tau=dual && imported ? double(block.get_field(tau_i)[h]) : means.tracer;
            double* tracer=dual ? state+fields*count+c : nullptr;
            project_star_cell(*model,x,dx,ref_rho,ref_gas,state+c,cells,gamma,
                l.density_eq ? l.pressure_eq.get()+c : nullptr,opts().pan_nodes,tracer,tau);
            if (l.density_eq && opts().pan_fallback!=fv_fallback::off) {
                const double theta=subcell_equilibrium_scale(state,state+4*count,cells,c,gamma);
                if (theta<0) throw std::domain_error("Inadmissible Pan FV reference mean");
                if (theta<1) for (int m=1;m<modes;++m) {
                    const int i=m*cells+c;
                    state[i]*=theta;
                    state[4*count+i]*=theta;
                    l.pressure_eq[i]=(gamma-1)*state[4*count+i];
                }
            }
            if (l.density_eq) for (int m=0;m<modes;++m) {
                const int i=m*cells+c;
                save_density(i,state[i]);
                l.energy_eq[i]=state[4*count+i];
            }
            if (imported) {
                const double rho=block.get_field(rho_i)[h],gas=block.get_field(egas_i)[h];
                if (rho!=ref_rho || gas!=ref_gas)
                    project_star_cell(*model,x,dx,rho,gas,state+c,cells,gamma,nullptr,opts().pan_nodes,tracer,tau);
                // A stationary STAR import carries the same shell-averaged
                // thermodynamic means as the prescribed initial model.
                for (int d=0;d<3;++d)
                    state[(1+d)*count+c]=block.get_field(sx_i+d)[h];
                limit_positive_cell(state+c,cells,gamma,nullptr,opts().pan_nodes);
            }
        }
        return;
    }
    const auto initial=get_problem();
    const double sample_width=opts().problem==HYDRO_MMS ? 0.0 : dx;
    for (int c=0;c<cells;++c) {
        const int index[]={c/(INX*INX),c/INX%INX,c%INX};
        double coeff[fields+1][modes]{}, equilibrium_energy[modes]{};
        for (int q=0;q<points;++q) {
            double x[3], u[fields+1];
            const int nodes[]={q/(nq*nq),q/nq%nq,q%nq};
            for (int d=0;d<3;++d) x[d]=origin[d]+(index[d]+0.5*(1+node(nodes[d])))*dx;
            if (reference) {
                // rho=1 and p=1-phi solve hydrostatic balance in the isolated box.
                u[0]=1;
                double kinetic=0;
                for (int d=0;d<3;++d) {
                    u[1+d]=perturbed ? -0.08*std::sin(3.14159265358979323846*x[d]/radius) : 0;
                    kinetic+=0.5*u[1+d]*u[1+d];
                }
                u[4]=kinetic;  // add the already projected equilibrium pressure below
            } else {
                auto value=initial(x[0],x[1],x[2],sample_width);
                u[0]=value[rho_i];
                for (int d=0;d<3;++d) u[1+d]=value[sx_i+d];
                u[4]=value[egas_i];
                if (dual) u[fields]=value[tau_i];
                if (l.density_eq) {
                    if (!(u[0]>0)) throw std::domain_error("Nonpositive Pan reference density");
                    const double thermal=u[4]-0.5*(u[1]*u[1]+u[2]*u[2]+u[3]*u[3])/u[0];
                    for (int m=0;m<modes;++m) equilibrium_energy[m]+=quad.project[q][m]*thermal;
                }
            }
            for (int f=0;f<fields+int(dual);++f) for (int m=0;m<modes;++m)
                coeff[f][m]+=quad.project[q][m]*u[f];
        }
        if (l.density_eq && opts().pan_fallback!=fv_fallback::off) {
            const double theta=subcell_equilibrium_scale(coeff[0],equilibrium_energy,1,0,gamma);
            if (theta<0) throw std::domain_error("Inadmissible Pan FV reference mean");
            if (theta<1) for (int m=1;m<modes;++m) {
                equilibrium_energy[m]*=theta;
                for (auto& field:coeff) field[m]*=theta;
            }
        }
        for (int m=0;m<modes;++m) {
            if (l.density_eq) {
                const int i=m*cells+c;
                save_density(i,coeff[0][m]);
                l.energy_eq[i]=equilibrium_energy[m];
                l.pressure_eq[i]=(gamma-1)*equilibrium_energy[m];
            }
            if (reference) {
                coeff[0][m]=(m==0);
                coeff[4][m]+=l.pressure_eq[m*cells+c]/(gamma-1);
            }
            for (int f=0;f<fields+int(dual);++f) state[(f*modes+m)*cells+c]=coeff[f][m];
        }
    }
}

// Evolved energy can be translated by any time-independent modal field.
// Subtracting the equilibrium binding contribution before projection avoids
// losing the small gas energy of a static, gravitationally bound atmosphere.
void stage_energy(double* out,const double* gas,const double* rho,const leaf& l,
        bool supplied,double sign) {
    if (!supplied) {
        convert_energy(out,gas,rho,l.phi.get(),0,sign,cells,1);
        return;
    }
    for (int c=0;c<cells;++c) {
        bool equal=true;
        for (int m=0;m<modes;++m) {
            const int i=m*cells+c;
            if (rho[i]!=l.density_eq[i] || l.phi[i]!=l.phi_eq[i]) { equal=false; break; }
        }
        if (equal) {
            if (out!=gas)
                for (int m=0;m<modes;++m) out[m*cells+c]=gas[m*cells+c];
            continue;
        }
        double binding[points];
        for (int q=0;q<points;++q) {
            double dr=0,ref=0,phi=0,dp=0;
            for (int m=0;m<modes;++m) {
                const int i=m*cells+c;
                const double v=quad.basis_value[q][m];
                ref+=v*l.density_eq[i];
                dr+=v*(rho[i]-l.density_eq[i]);
                phi+=v*l.phi[i];
                dp+=v*(l.phi[i]-l.phi_eq[i]);
            }
            binding[q]=0.5*(dr*phi+ref*dp);
        }
        for (int m=0;m<modes;++m) {
            double v=0;
            for (int q=0;q<points;++q) v+=quad.project[q][m]*binding[q];
            const int i=m*cells+c;
            out[i]=gas[i]+sign*v;
        }
    }
}

// This bound uses the same volume quadrature as the DG flux, and includes
// the P3 CFL factor and the sum of the three directional signal speeds.
template<bool Dual>
double inverse_step(const double* state,const double* gas,double dx,double gamma,double G4,
        node_rule nodes,const subcell_view& fv,double sw1) {
    constexpr int nf=fields+int(Dual);
    double largest=0;
    auto sample=[&](const double u[nf]) {
        const double p=Dual ? dual_pressure(u,1.0/u[0],gamma,sw1) : pressure(u,1.0/u[0],gamma);
        if (!(p>0 && u[0]>0 && std::isfinite(p+u[0]))) {
            largest=std::numeric_limits<double>::infinity();
            return;
        }
        const double speed=(std::abs(u[1])+std::abs(u[2])+std::abs(u[3]))/u[0]+3*std::sqrt(gamma*p/u[0]);
        largest=std::max(largest,std::max(7*speed/dx,std::sqrt(G4*u[0])));
    };
    for (int c=0;c<cells;++c) {
        const int id=fv.index ? fv.index[c] : -1;
        if (id>=0) {
            const auto* sub=fv.conserved+id*nf*subcells_per_cell;
            for (int s=0;s<subcells_per_cell;++s) {
                double u[nf];
                for (int f=0;f<4;++f) u[f]=sub[f*subcells_per_cell+s];
                u[4]=fv.gas_energy[id*subcells_per_cell+s];
                if constexpr (Dual) u[5]=sub[5*subcells_per_cell+s];
                sample(u);
            }
        } else if (nodes==node_rule::lobatto) {
            double values[nf][points];
            for (int f=0;f<nf;++f) {
                double coeff[modes];
                const auto* field=f==4 ? gas : state+f*count;
                for (int m=0;m<modes;++m) coeff[m]=field[m*cells+c];
                lobatto_volume(coeff,values[f]);
            }
            for (int q=0;q<points;++q) {
                double u[nf];
                for (int f=0;f<nf;++f) u[f]=values[f][q];
                sample(u);
            }
        } else for (const auto& row:quad.basis_value) {
            double u[nf]{};
            for (int m=0;m<modes;++m) {
                for (int f=0;f<4;++f) u[f]+=row[m]*state[(f*modes+m)*cells+c];
                u[4]+=row[m]*gas[m*cells+c];
                if constexpr (Dual) u[5]+=row[m]*state[(5*modes+m)*cells+c];
            }
            sample(u);
        }
    }
    return largest;
}

// Synchronize entropy only after an accepted full step. Energy is always the
// evolved conservative field. On DG cells use exact P3 mass weights (GL4)
// for the projection and retain the advected value at unreliable points.
void synchronize_entropy(leaf& l,const octree_rhs_input& in,double gamma,double sw2) {
    constexpr int stride[]={INX*INX,INX,1};
    const double inverse_gamma=1/gamma;
    double* state=l.base.get();
    for (int c=0;c<cells;++c) {
        double maximum=l.gas[c];
        for (int d=0;d<3;++d) {
            const int coordinate=c/stride[d]%INX;
            const int ij=(c/stride[(d+1)%3]%INX)*INX+c/stride[(d+2)%3]%INX;
            for (int high=0;high<=1;++high) {
                if (coordinate!=(high ? INX-1 : 0))
                    maximum=std::max(maximum,l.gas[c+(high ? stride[d] : -stride[d])]);
                else if (const auto* neighbor=in.ghost[2*d+high])
                    maximum=std::max(maximum,neighbor[ij]);
            }
        }
        const double threshold=sw2*std::max(maximum,0.0);
        const double mx=state[count+c],my=state[2*count+c],mz=state[3*count+c];
        const double mean_heat=l.gas[c]-0.5*(mx*mx+my*my+mz*mz)/state[c];
        if (!(mean_heat>threshold)) continue;
        auto* tau=state+fields*count+c;
        const int id=l.fv && !l.fv->layout.index.empty() ? l.fv->layout.index[c] : -1;
        if (id>=0) {
            auto* sub=l.fv->u.base.get()+id*l.fv->width();
            auto* sub_tau=sub+fields*subcells_per_cell;
            const auto* gas=l.fv->gas.get()+id*subcells_per_cell;
            bool changed=false;
            for (int j=0;j<subcells_per_cell;++j) {
                double momentum2=0;
                for (int d=1;d<=3;++d) {
                    const double m=sub[d*subcells_per_cell+j];
                    momentum2+=m*m;
                }
                const double heat=gas[j]-0.5*momentum2/sub[j];
                if (heat>std::max(threshold,sw2*gas[j])) {
                    sub_tau[j]=std::pow(heat,inverse_gamma);
                    changed=true;
                }
            }
            if (!changed) continue;
            subcell_reconstruct(sub_tau,tau,cells);
        } else {
            double values[points];
            bool changed=false;
            for (int q=0;q<points;++q) {
                double u[fields+1];
                for (int f=0;f<=fields;++f) {
                    const auto* coeff=f==4 ? l.gas.get()+c : state+f*count+c;
                    double value=coeff[0];
                    for (int m=1;m<modes;++m) value+=quad.basis_value[q][m]*coeff[m*cells];
                    u[f]=value;
                }
                const double heat=u[4]-0.5*(u[1]*u[1]+u[2]*u[2]+u[3]*u[3])/u[0];
                if (heat>std::max(threshold,sw2*u[4])) {
                    values[q]=std::pow(heat,inverse_gamma);
                    changed|=values[q]!=u[5];
                } else values[q]=u[5];
            }
            if (!changed) continue;
            for (int m=0;m<modes;++m) {
                double sum=0;
                for (int q=0;q<points;++q)
                    sum+=quad.project[q][m]*(m ? values[q]-values[0] : values[q]);
                tau[m*cells]=sum;
            }
        }
        limit_density_cell(tau,cells,in.nodes);
    }
}

void reconstruct(grid& grid,double* potential) {
    const double* halo=grid.hanawa_potential();
    for (int i=0;i<INX;++i) for (int j=0;j<INX;++j) for (int k=0;k<INX;++k) {
        const int c=(i*INX+j)*INX+k;
        reconstruct_potential(halo+grid::hanawa_potential_index(i,j,k),INX+6,grid.get_dx(),
            potential+c,nullptr,cells);
    }
}

// Spread local failures before the next MPI exchange or multigrid cycle.
template<class Fn> void collective_phase(MPI_Comm comm,Fn work) {
    std::exception_ptr error;
    try { work(); } catch (...) { error=std::current_exception(); }
    constexpr int no_failure=std::numeric_limits<int>::max();
    int reporter=no_failure;
    if (error) MPI_Comm_rank(comm,&reporter);
    const int local=reporter;
    MPI_Allreduce(MPI_IN_PLACE,&reporter,1,MPI_INT,MPI_MIN,comm);
    if (reporter==no_failure) return;
    // HPX can deliver a remote exception before the failing rank's exception.
    // Give both the same diagnostic, with no extra successful-path collective.
    std::string message;
    if (local==reporter) {
        try { std::rethrow_exception(error); }
        catch (const std::exception& ex) { message=ex.what(); }
        catch (...) { message="Unknown Pan stage exception"; }
    }
    int length=int(message.size());
    MPI_Bcast(&length,1,MPI_INT,reporter,comm);
    message.resize(length);
    MPI_Bcast(message.data(),length,MPI_CHAR,reporter,comm);
    throw std::runtime_error("Pan rank "+std::to_string(reporter)+": "+message);
}
}

octree_result advance_octree(MPI_Comm comm,const std::vector<multigrid::mesh_block>& mesh,
        const std::vector<grid*>& grids,const std::vector<std::array<int,3>>& coords,
        const std::vector<int>& levels,int level,int steps,double time) {
    const auto size=grids.size();
    const double radius=grid::get_scaling_factor(), dx=std::ldexp(2*radius/INX,-level);
    const double gamma=grid::get_fgamma(), G4=four_pi*grid_gravity_constant();
    const bool reference=opts().problem==PAN_HYDROSTATIC || opts().problem==PAN_PERTURBED;
    std::vector<std::unique_ptr<leaf>> storage(size);
    std::vector<octree_rhs_input> inputs(size);
    field unit_density;
    if (reference) {
        unit_density=allocate_field(count);
        std::fill_n(unit_density.get(),cells,1.0);
        std::fill_n(unit_density.get()+cells,count-cells,0.0);
    }
    auto each=[&](auto fn) {
        for (std::size_t b=0;b<size;++b) if (grids[b]) fn(b,*grids[b],*storage[b]);
    };
    const bool supplied_reference=opts().pan_equilibrium_initial && !reference;
    const bool have_reference=reference || supplied_reference;
    const bool dual_energy=opts().use_pan_dual_energy();
    const int state_fields=fields+int(dual_energy);
    const bool limiting=steps && opts().pan_limiter!=modal_limiter::none;
    const auto method=opts().pan_time_integrator;
    constexpr int plane=face_modes*INX*INX;
    cached_reference* cache=nullptr;
    bool matches=false;
    std::optional<test_problems::polytropic_star> star;
    collective_phase(comm,[&] {
        if (opts().problem==STAR)
            star.emplace(opts().star_n,opts().star_alpha,opts().star_rmax,opts().star_dr,
                opts().star_rho_center,opts().star_rho_out,opts().star_egas_out,gamma,grid_gravity_constant());
        auto& saved=communicator_reference(comm);
        if (have_reference) {
            cache=&saved;
            matches=saved.ready && saved.level==level && saved.degree==opts().boundary_multipole_degree &&
                saved.radius==radius && saved.G4==G4 && saved.cuda==opts().multigrid_cuda &&
                saved.supplied==supplied_reference && saved.coords==coords && saved.levels==levels &&
                std::equal(mesh.begin(),mesh.end(),saved.mesh.begin(),saved.mesh.end(),
                    [](auto a,auto b) { return a.position==b.position && a.refined==b.refined; });
        }
        saved.ready=false; // An exception invalidates the partly restored fields.
        if (!matches) saved=cached_reference{};
        for (std::size_t b=0;b<size;++b) if (grids[b]) {
            auto& l=*(storage[b]=std::make_unique<leaf>());
            l.resize(state_fields*count,method,steps!=0);
            if (have_reference) {
                l.pressure_eq=allocate_field(count);
                l.delta=allocate_field(3*count);
            }
            if (steps && opts().pan_fallback!=fv_fallback::off) {
                l.fv=std::make_unique<subcell_block>();
                l.fv->state_fields=state_fields;
            }
            if (cache && !saved.local.empty()) {
                auto& old=saved.local[b];
                l.density_eq=std::move(old.density);
                l.phi_eq=std::move(old.potential);
                l.g_eq=std::move(old.gradient);
                l.wall=std::move(old.wall);
            } else {
                if (have_reference) {
                    l.phi_eq=allocate_field(count);
                    l.g_eq=allocate_field(3*count);
                }
                for (int f=0;f<6;++f) if (coords[b][f/2]==((f%2) ? (1<<levels[b])-1 : 0))
                    l.wall[f]=allocate_field(plane*(have_reference ? 3 : 2));
            }
            if (supplied_reference || (reference && limiting)) l.energy_eq=allocate_field(count);
            if (supplied_reference) {
                if (!l.density_eq) l.density_eq=allocate_field(count);
                project_initial(*grids[b],l,l.stage.get(),false,false,gamma,radius,star ? &*star : nullptr,
                    matches ? &matches : nullptr);
            }
        }
    });
    int hit=matches;
    if (cache) MPI_Allreduce(MPI_IN_PLACE,&hit,1,MPI_INT,MPI_MIN,comm);
    pan_exchange halo(comm,mesh,coords,level,INX,levels);
    std::optional<octree_ldg> modal_poisson;
    isolated_dg_boundary isolated(comm,opts().boundary_multipole_degree,level,INX,dx,coords,levels);
    std::vector<octree_oe_block> oe(limiting ? size : 0);
    std::vector<const double*> modal_source(size);
    std::vector<double*> phi_out(size),g_out(size);
    std::vector<std::array<double*,6>> wall_out(size);
    std::vector<std::array<const double*,6>> boundary(size);
    enum class source { equilibrium, perturbation, rate };
    multigrid::solve_options opt;
    opt.half_width=radius;
    opt.gravitational_constant=G4/four_pi;
    opt.boundary_multipole_degree=opts().boundary_multipole_degree;
    opt.spatial_order=4;
    opt.hanawa_mullen=true;
    opt.signed_source=true;
    opt.cuda=opts().multigrid_cuda;
    opt.absolute_tolerance=0.0;
    multigrid::mesh_fields io;
    io.density=[&](std::size_t b,int i,int j,int k) {
        return modal_source[b][(i*INX+j)*INX+k]/G4;
    };
    io.stage_potential=[&](std::size_t b) { return grids[b]->allocate_hanawa_potential(); };
    std::optional<multigrid::mesh_solver> poisson;
    octree_result result{{0,0,false},0,0};
    auto solve=[&](source mode) {
        each([&](std::size_t b,grid&,leaf& l) {
            // The mass-only residual uses the first field. Its energy slot is
            // free throughout the two Poisson phases, including RK stage zero.
            double* src=l.rhs.get()+4*count;
            modal_source[b]=src;
            const double* eq=supplied_reference ? l.density_eq.get() : unit_density.get();
            for (int i=0;i<count;++i) {
                const double ref=have_reference ? eq[i] : 0.0;
                src[i]=G4*(mode==source::rate ? l.rhs[i] :
                    mode==source::equilibrium ? ref : inputs[b].gas[i]-ref);
            }
            phi_out[b]=mode==source::rate ? l.dot.get() : mode==source::equilibrium ? l.phi_eq.get() : l.phi.get();
            g_out[b]=mode==source::rate ? l.grad_dot.get() : mode==source::equilibrium ? l.g_eq.get() :
                have_reference ? l.delta.get() : l.gradient.get();
            for (int f=0;f<6;++f) if (l.wall[f]) {
                const int slot=mode==source::rate ? 1 : mode==source::equilibrium && have_reference ? 2 : 0;
                boundary[b][f]=wall_out[b][f]=l.wall[f].get()+slot*plane;
            }
        });
        if (!isolated.project(modal_source,wall_out)) {
            each([&](std::size_t b,grid&,leaf&) {
                std::fill_n(phi_out[b],count,0.0);
                std::fill_n(g_out[b],3*count,0.0);
            });
            result.gravity={0,0,true};
            return;
        }
        if (!poisson) {
            poisson.emplace(comm,opt,mesh,io);
            modal_poisson.emplace(comm,halo,INX,dx,coords,level,mesh,opts().multigrid_cuda,levels);
        }
        result.gravity=poisson->solve();
        if (!result.gravity.converged)
            throw std::runtime_error("Pan DG multigrid potential did not converge");
        each([&](std::size_t b,grid& block,leaf&) { reconstruct(block,phi_out[b]); });
        modal_poisson->solve(modal_source,phi_out,g_out,boundary);
    };
    if (hit) result.gravity=cache->result;
    else if (have_reference) solve(source::equilibrium);
    const auto equilibrium_result=result.gravity;
    collective_phase(comm,[&] {
        each([&](std::size_t b,grid& block,leaf& l) {
            if (reference) for (int i=0;i<count;++i)
                l.pressure_eq[i]=(i<cells ? 1.0 : 0.0)-l.phi_eq[i];
            if (reference && opts().pan_fallback!=fv_fallback::off) for (int c=0;c<cells;++c) {
                const double theta=subcell_equilibrium_scale(unit_density.get(),l.pressure_eq.get(),cells,c,gamma,true);
                if (theta<0) throw std::domain_error("Inadmissible Pan FV reference mean");
                if (theta<1) for (int m=1;m<modes;++m) l.pressure_eq[m*cells+c]*=theta;
            }
            if (!block.pan_state() && time!=0)
                throw std::runtime_error("Missing Pan DG coefficients for a noninitial leaf");
            const double* gas=block.pan_state();
            if (!gas) {
                if (!supplied_reference)
                    project_initial(block,l,l.stage.get(),reference,opts().problem==PAN_PERTURBED,
                        gamma,radius,star ? &*star : nullptr);
                gas=l.stage.get();
            }
            const double* rho_ref=supplied_reference ? l.density_eq.get() : unit_density.get();
            std::copy_n(gas,state_fields*count,l.base.get());
            for (int c=0;c<cells;++c) {
                if (dual_energy) {
                    limit_density_cell(l.base.get()+c,cells,opts().pan_nodes);
                    limit_density_cell(l.base.get()+fields*count+c,cells,opts().pan_nodes);
                } else limit_positive_cell(l.base.get()+c,cells,gamma,nullptr,opts().pan_nodes);
            }
            gravity_cells(l.base.get(),rho_ref,l.pressure_eq.get(),INX,block.get_dx(),gamma,G4,1,1,opts().pan_nodes,dual_energy,opts().dual_energy_sw1);
            inputs[b]={l.base.get(),l.gas.get(),rho_ref,l.pressure_eq.get(),
                l.phi.get(),l.gradient.get(),l.delta.get(),nullptr,nullptr,{},INX,block.get_dx(),gamma,G4};
            if (supplied_reference) inputs[b].eq_energy=l.energy_eq.get();
            inputs[b].outflow=!opts().reflect_bc;
            inputs[b].nodes=opts().pan_nodes;
            inputs[b].has_reference=have_reference;
            inputs[b].dual_energy=dual_energy;
            inputs[b].dual_energy_sw1=opts().dual_energy_sw1;
            inputs[b].outward_hydro=l.hydro_flux.data();
            for (int f=0;f<6;++f) inputs[b].wall_phi[f]=l.wall[f].get();
            if (limiting) {
                if (reference) {
                    for (int i=0;i<count;++i) l.energy_eq[i]=l.pressure_eq[i]/(gamma-1);
                    if (opts().pan_limiter==modal_limiter::linear) {
                        l.thermal_eq=allocate_field(count);
                        std::copy_n(l.energy_eq.get(),count,l.thermal_eq.get());
                    }
                    convert_energy(l.energy_eq.get(),l.energy_eq.get(),rho_ref,l.phi_eq.get(),0,1,cells,1);
                }
                oe[b]={nullptr,have_reference ? rho_ref : nullptr,l.energy_eq.get(),l.gas.get(),l.rhs.get()};
                oe[b].outflow=!opts().reflect_bc;
                oe[b].dual_energy=dual_energy;
                oe[b].sw1=opts().dual_energy_sw1;
                oe[b].dx=block.get_dx();
            }
        });
    });
    auto potential=[&] {
        solve(source::perturbation);
        if (!have_reference) return;
        each([&](std::size_t,grid&,leaf& l) {
            for (auto& wall:l.wall) if (wall)
                for (int i=0;i<plane;++i) wall[i]+=wall[2*plane+i];
            for (int i=0;i<count;++i) l.phi[i]+=l.phi_eq[i];
            for (int i=0;i<3*count;++i) l.gradient[i]=l.delta[i]+l.g_eq[i];
        });
    };
    potential();
    // A changed mesh changes the discrete gravitational binding. Preserve
    // each old total-energy mean when admissible; if a cold cell cannot
    // supply its entire correction, share the deficit among cells with
    // positive thermal energy. No mass or momentum is redistributed.
    if (time>0 && !opts().unigrid) {
        long double amounts[2]{};
        auto thermal=[](const leaf& l,int c) {
            double t=l.base[4*count+c];
            for (int d=1;d<=3;++d) {
                const double momentum=l.base[d*count+c];
                t-=0.5*momentum*momentum/l.base[c];
            }
            return t;
        };
        each([&](std::size_t,grid& block,leaf& l) {
            const double dx=block.get_dx(), volume=dx*dx*dx;
            for (int c=0;c<cells;++c) {
                const int h=hindex(c/(INX*INX)+H_BW,c/INX%INX+H_BW,c%INX+H_BW);
                double rho_phi=0;
                for (int m=0;m<modes;++m) rho_phi+=l.base[m*cells+c]*l.phi[m*cells+c]/inv_mass(m);
                const double local=0.5*(block.get_field(pot_i)[h]-rho_phi);
                if (dual_energy) {
                    // Retain each remapped total-energy mean. The separately
                    // transported tracer provides pressure in cold cells.
                    l.base[4*count+c]+=local;
                    continue;
                }
                const double before=thermal(l,c);
                // Keep half the old internal energy when the direct correction
                // would deplete it, then use the strictly positive remainder.
                const double accepted=std::max(local,-0.5*before);
                l.gas[c]=accepted;
                amounts[0]+=(local-accepted)*volume;
                amounts[1]+=(before+accepted)*volume;
            }
        });
        if (!dual_energy) {
            MPI_Allreduce(MPI_IN_PLACE,amounts,2,MPI_LONG_DOUBLE,MPI_SUM,comm);
            if (!(amounts[1]>0 && amounts[0]+amounts[1]>0))
                throw std::domain_error("AMR gravity remap has insufficient total thermal energy");
            const double distribute=double(amounts[0]/amounts[1]);
            collective_phase(comm,[&] { each([&](std::size_t,grid&,leaf& l) {
                for (int c=0;c<cells;++c) {
                    const double change=l.gas[c]+distribute*(thermal(l,c)+l.gas[c]);
                    if (change==0) continue;
                    l.base[4*count+c]+=change;
                    // The remapped binding and the solved potential both use this
                    // density polynomial. Limit the thermal profile at fixed rho.
                    limit_thermal_cell(l.base.get()+c,l.base.get()+4*count+c,cells,gamma,opts().pan_nodes);
                }
            }); });
        }
    }
    collective_phase(comm,[&] { each([&](std::size_t,grid&,leaf& l) {
        stage_energy(l.base.get()+4*count,l.base.get()+4*count,l.base.get(),l,supplied_reference,1);
    }); });
    const auto residual=[&](std::size_t b,grid&,leaf& l) {
#ifdef OCTOTIGER_HAVE_PAN_CUDA
        if (opts().hydro_device_kernel_type==interaction_device_kernel_type::CUDA) {
            octree_rhs_cuda(inputs[b],l.rhs.get(),&l.wall_flux);
            return;
        }
#endif
        octree_rhs_simd(inputs[b],l.rhs.get(),&l.wall_flux);
    };

    const auto sync=[&] {
        halo.fill_energy_max(inputs);
        collective_phase(comm,[&] { each([&](std::size_t b,grid&,leaf& l) {
            synchronize_entropy(l,inputs[b],gamma,opts().dual_energy_sw2);
        }); });
    };

    // Both explicit time methods evaluate exactly this same conservative
    // spatial residual, including phi(rho) and phi_dot(rho_dot).
    for (int step=0;step<steps;++step) {
        double dt=0;
        auto evaluate=[&](int slot) {
            const bool initial=slot<0;
            each([&](std::size_t b,grid&,leaf& l) {
                inputs[b].gas=l.time_state(slot).get();
                inputs[b].phi_dot=nullptr;
                inputs[b].g_dot=nullptr;
            });
            if (step || !initial) potential();
            auto gas_state=[&](std::size_t b,grid&,leaf& l) {
                double* u=l.time_state(slot).get();
                stage_energy(l.gas.get(),u+4*count,u,l,supplied_reference,-1);
                if (dual_energy) return;
                int c=0;
                try {
                    for (;c<cells;++c) limit_thermal_cell(u+c,l.gas.get()+c,cells,gamma,opts().pan_nodes);
                } catch (const std::domain_error& ex) {
                    const double mean[]={u[c],u[count+c],u[2*count+c],u[3*count+c],l.gas[c]};
                    char info[512];
                    std::snprintf(info,sizeof info,
                        "level=%d leaf=(%d,%d,%d) cell=(%d,%d,%d) time=%.17g dt=%.17g "
                        "rho=%.17g gas_energy=%.17g pressure=%.17g conserved_energy=%.17g",
                        levels[b],coords[b][0],coords[b][1],coords[b][2],c/(INX*INX),c/INX%INX,c%INX,
                        time+result.elapsed_time,dt,mean[0],mean[4],pressure(mean,1.0/mean[0],gamma),u[4*count+c]);
                    throw std::domain_error(std::string(ex.what())+" "+info);
                }
            };
            collective_phase(comm,[&] { each(gas_state); });
            if (dual_energy && initial && step) {
                // Synchronize the representation accepted by the preceding
                // step before selecting FV cells for this step.
                each([&](std::size_t,grid&,leaf& l) {
                    if (l.fv) l.fv->recover(l.base.get(),l.gas.get(),-1,gamma,opts().pan_nodes);
                });
                sync();
            }
            if (opts().pan_fallback!=fv_fallback::off) {
                int remapped=0;
                collective_phase(comm,[&] { each([&](std::size_t b,grid& grid_block,leaf& l) {
                    auto& fv=*l.fv;
                    auto* u=l.time_state(slot).get();
                    if (initial) {
                        auto* ref=supplied_reference ? l.energy_eq.get() : nullptr;
                        if (reference) {
                            ref=l.rhs.get()+4*count;
                            for (int i=0;i<count;++i) ref[i]=l.pressure_eq[i]/(gamma-1);
                        }
                        remapped|=fv.initialize(u,l.gas.get(),have_reference ? inputs[b].rho_eq : nullptr,
                            ref,gamma,method,opts().pan_fallback==fv_fallback::always,opts().pan_nodes,
                            step==0 ? &grid_block.pan_subcells() : nullptr);
                    }
                    inputs[b].fv=fv.view(slot);
                }); });
                if (initial) {
                    MPI_Allreduce(MPI_IN_PLACE,&remapped,1,MPI_INT,MPI_MAX,comm);
                    if (remapped) { potential(); collective_phase(comm,[&] { each(gas_state); }); }
                    halo.prepare_fv(inputs,!have_reference,dual_energy);
                }
                collective_phase(comm,[&] { each([&](std::size_t,grid&,leaf& l) {
                    l.fv->recover(l.time_state(slot).get(),l.gas.get(),slot,gamma,opts().pan_nodes);
                }); });
            }
            if (initial) {
                double rate=0;
                each([&](std::size_t b,grid& block,leaf& l) {
                    const auto cfl=dual_energy ? inverse_step<true> : inverse_step<false>;
                    rate=std::max(rate,cfl(l.base.get(),l.gas.get(),block.get_dx(),gamma,G4,
                        inputs[b].nodes,inputs[b].fv,opts().dual_energy_sw1));
                });
                MPI_Allreduce(MPI_IN_PLACE,&rate,1,MPI_DOUBLE,MPI_MAX,comm);
                if (!(rate>0 && std::isfinite(rate))) throw std::domain_error("Invalid Pan DG stage state");
                dt=opts().cfl/rate;
                if (opts().hard_dt>0) dt=std::min(dt,double(opts().hard_dt));
                if (opts().stop_time>0)
                    dt=std::min(dt,(double(opts().stop_time)-time-result.elapsed_time)/(steps-step));
                if (!(dt>0 && std::isfinite(dt))) throw std::runtime_error("Invalid Pan DG timestep");
            }
            halo.fill(inputs,0,8,!have_reference && !dual_energy);
            collective_phase(comm,[&] { each(residual); });
            solve(source::rate);
            each([&](std::size_t b,grid&,leaf& l) {
                inputs[b].phi_dot=l.dot.get();
                inputs[b].g_dot=l.grad_dot.get();
            });
            halo.fill(inputs,8,10);
            collective_phase(comm,[&] { each(residual); });
        };
        auto restrict_density=[&](leaf& l,int slot) {
            double* u=l.time_state(slot).get();
            // Selected cells evolve their subcell means throughout this
            // timestep. Reconstruct those after any DG-only filter.
            if (l.fv) {
                auto* compact=l.fv->u.time_state(slot).get();
                for (std::size_t i=0;i<l.fv->layout.selected.size();++i) {
                    auto* cell=compact+i*l.fv->width();
                    if (subcell_limit_density(cell)<0)
                        throw std::domain_error("Inadmissible Pan FV mean density after a time stage");
                    if (dual_energy && subcell_limit_density(cell+fields*subcells_per_cell)<0)
                        throw std::domain_error("Inadmissible Pan FV mean entropy tracer after a time stage");
                }
                subcell_restore(l.fv->layout,compact,u,cells,state_fields,state_fields);
            }
            for (int c=0;c<cells;++c) {
                limit_density_cell(u+c,cells,opts().pan_nodes);
                if (dual_energy) limit_density_cell(u+fields*count+c,cells,opts().pan_nodes);
            }
        };
        auto limit=[&](int slot,int stage) {
            if (limiting && opts().pan_limiter==modal_limiter::oe) {
                each([&](std::size_t b,grid&,leaf& l) {
                    const auto* u=l.time_state(slot).get();
                    oe[b].state=l.time_state(slot).get();
                    oe[b].scratch=l.rhs.get();
                    for (int c=0;c<cells;++c) {
                        double binding=0;
                        for (int m=0;m<modes;++m) {
                            const int i=m*cells+c;
                            binding+=(supplied_reference ?
                                (u[i]-l.density_eq[i])*l.phi[i]+l.density_eq[i]*(l.phi[i]-l.phi_eq[i]) :
                                u[i]*l.phi[i])/inv_mass(m);
                        }
                        l.gas[c]=u[4*count+c]-0.5*binding;
                    }
                });
                const oe_stage_context context{coords,integrator_names[int(method)],time+result.elapsed_time,step+1,stage};
                apply_octree_oe(comm,halo,oe,INX,dx,gamma,dt,
                    opts().hydro_device_kernel_type==interaction_device_kernel_type::CUDA,&context);
            }
            if (limiting && opts().pan_limiter==modal_limiter::linear) {
                collective_phase(comm,[&] { each([&](std::size_t b,grid&,leaf& l) {
                    restrict_density(l,slot);
                    inputs[b].gas=l.time_state(slot).get();
                }); });
                potential();
                collective_phase(comm,[&] { each([&](std::size_t b,grid&,leaf& l) {
                    double* u=l.time_state(slot).get();
                    stage_energy(l.gas.get(),u+4*count,u,l,supplied_reference,-1);
                    oe[b].state=u;
                    oe[b].scratch=l.rhs.get();
                    oe[b].gas_energy_eq=supplied_reference ? l.energy_eq.get() : l.thermal_eq.get();
                }); });
                apply_octree_linear(comm,halo,oe,INX,gamma,
                    opts().hydro_device_kernel_type==interaction_device_kernel_type::CUDA);
            }
            collective_phase(comm,[&] { each([&](std::size_t,grid&,leaf& l) {
                restrict_density(l,slot);
            }); });
        };
        if (method==time_integrator::ader) {
            ader4::step([&](int node,double,bool corrector) {
                evaluate(node);
                each([&](std::size_t,grid&,leaf& l) {
                    if (node<0) {
                        l.step_outflow=0;
                        l.step_hydro.fill(0);
                    } else {
                        // Keep each full RHS without an extra modal field copy.
                        l.time_state(node).swap(l.rhs);
                        if (l.fv) l.fv->u.time_state(node).swap(l.fv->u.rhs);
                        if (corrector) {
                            const double w=dt*ader4::weight(node);
                            l.step_outflow+=w*l.wall_flux;
                            for (int f=0;f<4;++f) l.step_hydro[f]+=w*l.hydro_flux[f];
                        }
                    }
                });
            },[&](ader4::operation op) {
                each([&](std::size_t,grid&,leaf& l) {
                    l.ader(op,dt);
                    if (l.fv) l.fv->u.ader(op,dt);
                });
                if (op==ader4::operation::correct) limit(0,1);
                else collective_phase(comm,[&] { each([&](std::size_t,grid&,leaf& l) {
                    for (int i=0;i<ader4::nodes;++i) restrict_density(l,i);
                }); });
            });
        } else {
            for (int rk=0;rk<rk_stages(method);++rk) {
                const int slot=rk==0 ? -1 : 0;
                evaluate(slot);
                const auto rule=rk_stage_at(method,rk);
                each([&](std::size_t,grid&,leaf& l) {
                    l.rk(slot,rule,dt);
                    if (l.fv) l.fv->u.rk(slot,rule,dt);
                    l.step_outflow=rule.update(0.,rk ? l.step_outflow : 0.,dt*l.wall_flux,&l.partial_flux[4]);
                    for (int f=0;f<4;++f)
                        l.step_hydro[f]=rule.update(0.,rk ? l.step_hydro[f] : 0.,dt*l.hydro_flux[f],&l.partial_flux[f]);
                });
                limit(0,rk+1);
            }
        }
        each([&](std::size_t b,grid&,leaf& l) {
            for (int f=0;f<4;++f) l.hydro_out[f]+=l.step_hydro[f];
            l.outflow+=l.step_outflow;
            l.base.swap(l.stage);
            if (l.fv) l.fv->u.base.swap(l.fv->u.stage);
            inputs[b].gas=l.base.get();
        });
        result.elapsed_time+=dt;
        result.last_dt=dt;
    }
    if (steps) potential();

    double sums[3]={0,0,0}, momentum=0;
    const auto recover_final=[&](std::size_t,grid&,leaf& l) {
        stage_energy(l.gas.get(),l.base.get()+4*count,l.base.get(),l,supplied_reference,-1);
        if (!dual_energy) for (int c=0;c<cells;++c)
            limit_thermal_cell(l.base.get()+c,l.gas.get()+c,cells,gamma,opts().pan_nodes);
        if (l.fv) l.fv->recover(l.base.get(),l.gas.get(),-1,gamma,opts().pan_nodes);
    };
    if (dual_energy && steps) {
        // On the dual branch recovery is just a binding-energy conversion.
        each(recover_final);
        sync();
    }
    collective_phase(comm,[&] {
        each([&](std::size_t b,grid& block,leaf& l) {
            if (!(dual_energy && steps)) recover_final(b,block,l);
            std::copy_n(l.gas.get(),count,l.base.get()+4*count);
            gravity_cells(l.base.get(),inputs[b].rho_eq,l.pressure_eq.get(),INX,block.get_dx(),gamma,G4,1,1,opts().pan_nodes,dual_energy,opts().dual_energy_sw1);
            block.allocate_pan_state();
        });
    });
    each([&](std::size_t,grid& block,leaf& l) {
        const double dx=block.get_dx();
        block.add_pan_outflow(l.hydro_out);
        block.add_energy_outflow(l.outflow);
        sums[2]+=l.outflow;
        std::copy_n(l.base.get(),block.pan_state_size(),block.pan_state());
        if (l.fv) l.fv->store(block.pan_subcells());
        else if (steps) block.pan_subcells().resize(0);
        for (int i=0;i<INX;++i) for (int j=0;j<INX;++j) for (int k=0;k<INX;++k) {
            const int c=(i*INX+j)*INX+k, h=hindex(i+H_BW,j+H_BW,k+H_BW);
            const double rho=l.base[c];
            block.get_field(rho_i)[h]=rho;
            block.get_field(spc_i)[h]=rho;
            double kinetic=0, product=0;
            std::array<double,3> acceleration;
            for (int d=0;d<3;++d) {
                const double mom=l.base[(1+d)*count+c];
                block.get_field(sx_i+d)[h]=mom;
                momentum=std::max(momentum,std::abs(mom));
                if (!dual_energy) kinetic+=0.5*mom*mom/rho;
                acceleration[d]=-l.gradient[d*count+c];
            }
            for (int m=0;m<modes;++m)
                product+=l.base[m*cells+c]*l.phi[m*cells+c]/inv_mass(m);
            const double gas=l.gas[c];
            block.get_field(egas_i)[h]=gas;
            block.get_field(tau_i)[h]=dual_energy ? l.base[fields*count+c] : std::pow(gas-kinetic,1/gamma);
            block.get_field(pot_i)[h]=product;
            block.set_gravity_cell(i,j,k,l.phi[c],acceleration);
            sums[0]+=gas*dx*dx*dx;
            sums[1]+=0.5*product*dx*dx*dx;
        }
    });
    int rank=0;
    MPI_Comm_rank(comm,&rank);
    MPI_Allreduce(MPI_IN_PLACE,sums,3,MPI_DOUBLE,MPI_SUM,comm);
    MPI_Allreduce(MPI_IN_PLACE,&momentum,1,MPI_DOUBLE,MPI_MAX,comm);
    if (rank==0) std::printf("pan_time=%.17g pan_gas_energy=%.17g pan_binding_energy=%.17g "
        "pan_total_energy=%.17g pan_boundary_energy=%.17g pan_max_momentum=%.17g\n",
        time+result.elapsed_time,sums[0],sums[1],sums[0]+sums[1],sums[2],momentum);
    if (cache) collective_phase(comm,[&] {
        cache->level=level;
        cache->degree=opts().boundary_multipole_degree;
        cache->radius=radius;
        cache->G4=G4;
        cache->cuda=opts().multigrid_cuda;
        cache->supplied=supplied_reference;
        cache->result=equilibrium_result;
        cache->coords=coords;
        cache->levels=levels;
        cache->mesh=mesh;
        cache->local.resize(size);
        each([&](std::size_t b,grid&,leaf& l) {
            auto& saved=cache->local[b];
            saved.potential=std::move(l.phi_eq);
            saved.gradient=std::move(l.g_eq);
            saved.density=std::move(l.density_eq);
            saved.wall=std::move(l.wall);
        });
        cache->ready=true;
    });
    return result;
}
} // namespace octotiger::pan_dg

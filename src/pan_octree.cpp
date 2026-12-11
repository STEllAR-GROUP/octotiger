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
#include "octotiger/unitiger/pan_dg_gravity.hpp"
#include "octotiger/unitiger/pan_dg_octree_rhs.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <limits>
#include <memory>
#include <optional>

namespace octotiger::pan_dg {
namespace {
constexpr int cells=INX*INX*INX, count=modes*cells, points=nq*nq*nq;
constexpr double four_pi=12.56637061435917295385;
using field=std::unique_ptr<double[]>;

// Local temporaries last for one batch, and only exist on uncovered leaves.
// The native grid owns the persistent, checkpointed gas modes.
struct leaf {
    field base=allocate_field(fields*count), stage=allocate_field(fields*count);
    field rhs=allocate_field(fields*count), gas=allocate_field(count);
    field density_eq;  // allocated only for a supplied nonuniform reference model
    field pressure_eq=allocate_field(count), phi_eq, g_eq;
    field phi=allocate_field(count), gradient=allocate_field(3*count), delta=allocate_field(3*count);
    field dot=allocate_field(count), grad_dot=allocate_field(3*count);
    field energy_eq;
    std::array<field,6> wall;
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
            project_star_cell(*model,x,dx,ref_rho,ref_gas,state+c,cells,gamma,
                l.density_eq ? l.pressure_eq.get()+c : nullptr);
            if (l.density_eq) for (int m=0;m<modes;++m) {
                const int i=m*cells+c;
                save_density(i,state[i]);
                l.energy_eq[i]=state[4*count+i];
            }
            if (!block.pan_state() && !opts().restart_filename.empty()) {
                const auto h=hindex(i+H_BW,j+H_BW,k+H_BW);
                const double rho=block.get_field(rho_i)[h],gas=block.get_field(egas_i)[h];
                if (rho!=ref_rho || gas!=ref_gas)
                    project_star_cell(*model,x,dx,rho,gas,state+c,cells,gamma);
                // A stationary STAR import carries the same shell-averaged
                // thermodynamic means as the prescribed initial model.
                for (int d=0;d<3;++d)
                    state[(1+d)*count+c]=block.get_field(sx_i+d)[h];
                limit_positive_cell(state+c,cells,gamma);
            }
        }
        return;
    }
    const auto initial=get_problem();
    const double sample_width=opts().problem==HYDRO_MMS ? 0.0 : dx;
    for (int c=0;c<cells;++c) {
        const int index[]={c/(INX*INX),c/INX%INX,c%INX};
        double coeff[fields][modes]{}, equilibrium_energy[modes]{};
        for (int q=0;q<points;++q) {
            double x[3], u[fields];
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
                if (l.density_eq) {
                    if (!(u[0]>0)) throw std::domain_error("Nonpositive Pan reference density");
                    const double thermal=u[4]-0.5*(u[1]*u[1]+u[2]*u[2]+u[3]*u[3])/u[0];
                    for (int m=0;m<modes;++m) equilibrium_energy[m]+=quad.project[q][m]*thermal;
                }
            }
            for (int f=0;f<fields;++f) for (int m=0;m<modes;++m)
                coeff[f][m]+=quad.project[q][m]*u[f];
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
            for (int f=0;f<fields;++f) state[(f*modes+m)*cells+c]=coeff[f][m];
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
double inverse_step(const double* state,const double* gas,double dx,double gamma,double G4) {
    double largest=0;
    for (int c=0;c<cells;++c) for (const auto& row:quad.basis_value) {
        double u[fields]{};
        for (int m=0;m<modes;++m) {
            for (int f=0;f<4;++f) u[f]+=row[m]*state[(f*modes+m)*cells+c];
            u[4]+=row[m]*gas[m*cells+c];
        }
        const double p=pressure(u,1.0/u[0],gamma);
        if (!(p>0 && u[0]>0 && std::isfinite(p+u[0])))
            return std::numeric_limits<double>::infinity();
        const double speed=(std::abs(u[1])+std::abs(u[2])+std::abs(u[3]))/u[0]+
            3*std::sqrt(gamma*p/u[0]);
        largest=std::max(largest,std::max(7*speed/dx,std::sqrt(G4*u[0])));
    }
    return largest;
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
    int failed=bool(error);
    MPI_Allreduce(MPI_IN_PLACE,&failed,1,MPI_INT,MPI_MAX,comm);
    if (error) std::rethrow_exception(error);
    if (failed) throw std::runtime_error("Pan DG stage failed on another locality");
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
    auto unit_density=allocate_field(count);
    std::fill_n(unit_density.get(),cells,1.0);
    std::fill_n(unit_density.get()+cells,count-cells,0.0);
    auto each=[&](auto fn) {
        for (std::size_t b=0;b<size;++b) if (grids[b]) fn(b,*grids[b],*storage[b]);
    };
    const bool supplied_reference=opts().pan_equilibrium_initial && !reference;
    const bool have_reference=reference || supplied_reference;
    const bool limiting=steps && opts().pan_oe;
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
            if (cache && !saved.local.empty()) {
                auto& old=saved.local[b];
                l.density_eq=std::move(old.density);
                l.phi_eq=std::move(old.potential);
                l.g_eq=std::move(old.gradient);
                l.wall=std::move(old.wall);
            } else {
                l.phi_eq=allocate_field(count);
                l.g_eq=allocate_field(3*count);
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
            g_out[b]=mode==source::rate ? l.grad_dot.get() : mode==source::equilibrium ? l.g_eq.get() : l.delta.get();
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
    else solve(source::equilibrium);
    const auto equilibrium_result=result.gravity;
    collective_phase(comm,[&] {
        each([&](std::size_t b,grid& block,leaf& l) {
            if (!supplied_reference) for (int i=0;i<count;++i)
                l.pressure_eq[i]=(i<cells ? 1.0 : 0.0)-l.phi_eq[i];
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
            std::copy_n(gas,fields*count,l.base.get());
            for (int c=0;c<cells;++c) limit_positive_cell(l.base.get()+c,cells,gamma);
            gravity_cells(l.base.get(),rho_ref,l.pressure_eq.get(),INX,block.get_dx(),gamma,G4,1,1);
            inputs[b]={l.base.get(),l.gas.get(),rho_ref,l.pressure_eq.get(),
                l.phi.get(),l.gradient.get(),l.delta.get(),nullptr,nullptr,{},INX,block.get_dx(),gamma,G4};
            if (supplied_reference) inputs[b].eq_energy=l.energy_eq.get();
            inputs[b].outflow=!opts().reflect_bc;
            inputs[b].outward_hydro=l.hydro_flux.data();
            for (int f=0;f<6;++f) inputs[b].wall_phi[f]=l.wall[f].get();
            if (limiting) {
                if (reference) {
                    for (int i=0;i<count;++i) l.energy_eq[i]=l.pressure_eq[i]/(gamma-1);
                    convert_energy(l.energy_eq.get(),l.energy_eq.get(),rho_ref,l.phi_eq.get(),0,1,cells,1);
                }
                oe[b]={nullptr,have_reference ? rho_ref : nullptr,l.energy_eq.get(),l.gas.get(),l.rhs.get()};
                oe[b].outflow=!opts().reflect_bc;
                oe[b].dx=block.get_dx();
            }
        });
    });
    auto potential=[&] {
        solve(source::perturbation);
        each([&](std::size_t,grid&,leaf& l) {
            if (have_reference) for (auto& wall:l.wall) if (wall)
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
                const double before=thermal(l,c);
                // Keep half the old internal energy when the direct correction
                // would deplete it, then use the strictly positive remainder.
                const double accepted=std::max(local,-0.5*before);
                l.gas[c]=accepted;
                amounts[0]+=(local-accepted)*volume;
                amounts[1]+=(before+accepted)*volume;
            }
        });
        MPI_Allreduce(MPI_IN_PLACE,amounts,2,MPI_LONG_DOUBLE,MPI_SUM,comm);
        if (!(amounts[1]>0 && amounts[0]+amounts[1]>0))
            throw std::domain_error("AMR gravity remap has insufficient total thermal energy");
        const double distribute=double(amounts[0]/amounts[1]);
        collective_phase(comm,[&] { each([&](std::size_t,grid&,leaf& l) {
            for (int c=0;c<cells;++c) {
                const double change=l.gas[c]+distribute*(thermal(l,c)+l.gas[c]);
                if (change==0) continue;
                l.base[4*count+c]+=change;
                limit_positive_cell(l.base.get()+c,cells,gamma);
            }
        }); });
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

    constexpr double beta[]={1,0.25,2.0/3.0};
    for (int step=0;step<steps;++step) {
        double dt=0;
        for (int rk=0;rk<3;++rk) {
            each([&](std::size_t b,grid&,leaf& l) {
                inputs[b].gas=rk==0 ? l.base.get() : l.stage.get();
                inputs[b].phi_dot=nullptr;
                inputs[b].g_dot=nullptr;
            });
            if (step || rk) potential();
            double rate=0;
            collective_phase(comm,[&] { each([&](std::size_t,grid& block,leaf& l) {
                double* u=rk==0 ? l.base.get() : l.stage.get();
                stage_energy(l.gas.get(),u+4*count,u,l,supplied_reference,-1);
                for (int c=0;c<cells;++c) limit_thermal_cell(u+c,l.gas.get()+c,cells,gamma);
                if (!rk) rate=std::max(rate,inverse_step(u,l.gas.get(),block.get_dx(),gamma,G4));
            }); });
            if (!rk) {
                MPI_Allreduce(MPI_IN_PLACE,&rate,1,MPI_DOUBLE,MPI_MAX,comm);
                if (!(rate>0 && std::isfinite(rate))) throw std::domain_error("Invalid Pan DG stage state");
                dt=opts().cfl/rate;
                if (opts().hard_dt>0) dt=std::min(dt,double(opts().hard_dt));
                if (opts().stop_time>0)
                    dt=std::min(dt,(double(opts().stop_time)-time-result.elapsed_time)/(steps-step));
                if (!(dt>0 && std::isfinite(dt))) throw std::runtime_error("Invalid Pan DG timestep");
            }
            halo.fill(inputs,0,8);
            collective_phase(comm,[&] { each(residual); });
            solve(source::rate);
            each([&](std::size_t b,grid&,leaf& l) {
                inputs[b].phi_dot=l.dot.get();
                inputs[b].g_dot=l.grad_dot.get();
            });
            halo.fill(inputs,8,10);
            collective_phase(comm,[&] {
                each([&](std::size_t b,grid& block,leaf& l) {
                    residual(b,block,l);
                    l.step_outflow=beta[rk]*((rk ? l.step_outflow : 0.0)+dt*l.wall_flux);
                    for (int f=0;f<4;++f)
                        l.step_hydro[f]=beta[rk]*((rk ? l.step_hydro[f] : 0.0)+dt*l.hydro_flux[f]);
                    const auto* u=inputs[b].gas;
                    for (int i=0;i<fields*count;++i)
                        l.stage[i]=l.base[i]+beta[rk]*((u[i]-l.base[i])+dt*l.rhs[i]);
                });
            });
            if (limiting) {
                each([&](std::size_t b,grid&,leaf& l) {
                    oe[b].state=l.stage.get();
                    for (int c=0;c<cells;++c) {
                        double binding=0;
                        for (int m=0;m<modes;++m) {
                            const int i=m*cells+c;
                            binding+=(supplied_reference ?
                                (l.stage[i]-l.density_eq[i])*l.phi[i]+l.density_eq[i]*(l.phi[i]-l.phi_eq[i]) :
                                l.stage[i]*l.phi[i])/inv_mass(m);
                        }
                        l.gas[c]=l.stage[4*count+c]-0.5*binding;
                    }
                });
                apply_octree_oe(comm,halo,oe,INX,dx,gamma,dt,
                    opts().hydro_device_kernel_type==interaction_device_kernel_type::CUDA);
            }
            collective_phase(comm,[&] { each([&](std::size_t,grid&,leaf& l) {
                for (int c=0;c<cells;++c) limit_density_cell(l.stage.get()+c,cells);
            }); });
        }
        each([&](std::size_t b,grid&,leaf& l) {
            for (int f=0;f<4;++f) l.hydro_out[f]+=l.step_hydro[f];
            l.outflow+=l.step_outflow;
            l.base.swap(l.stage);
            inputs[b].gas=l.base.get();
        });
        result.elapsed_time+=dt;
        result.last_dt=dt;
    }
    if (steps) potential();

    double sums[3]={0,0,0}, momentum=0;
    collective_phase(comm,[&] {
        each([&](std::size_t b,grid& block,leaf& l) {
            stage_energy(l.gas.get(),l.base.get()+4*count,l.base.get(),l,supplied_reference,-1);
            for (int c=0;c<cells;++c) limit_thermal_cell(l.base.get()+c,l.gas.get()+c,cells,gamma);
            std::copy_n(l.gas.get(),count,l.base.get()+4*count);
            gravity_cells(l.base.get(),inputs[b].rho_eq,l.pressure_eq.get(),INX,block.get_dx(),gamma,G4,1,1);
            block.allocate_pan_state();
        });
    });
    each([&](std::size_t,grid& block,leaf& l) {
        const double dx=block.get_dx();
        block.add_pan_outflow(l.hydro_out);
        block.add_energy_outflow(l.outflow);
        sums[2]+=l.outflow;
        std::copy_n(l.base.get(),fields*count,block.pan_state());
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
                kinetic+=0.5*mom*mom/rho;
                acceleration[d]=-l.gradient[d*count+c];
            }
            for (int m=0;m<modes;++m)
                product+=l.base[m*cells+c]*l.phi[m*cells+c]/inv_mass(m);
            const double gas=l.gas[c];
            block.get_field(egas_i)[h]=gas;
            block.get_field(tau_i)[h]=std::pow(gas-kinetic,1/gamma);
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

// Distributed under the Boost Software License, Version 1.0.
#pragma once
#include "octotiger/unitiger/pan_mortar.hpp"

namespace octotiger::pan_dg {
UNITIGER_HD inline double subcell_point(const double* modal,int cells,int cell,const double* x) {
    double sum=modal[cell];
    for (int m=1;m<modes;++m) sum+=modal[m*cells+cell]*basis(m,x[0],x[1],x[2]);
    return sum;
}
struct subcell_trace {
    double u[fields+1], reference;
    double phi, g, dot, gdot;
};

UNITIGER_HD inline const double* compact_thermal(const subcell_view& v,int id,int stride=fields) {
    return v.gas_energy ? v.gas_energy+id*subcells_per_cell
        : v.conserved+(id*stride+4)*subcells_per_cell;
}
UNITIGER_HD inline double subcell_reference_value(const octree_rhs_input& v,const double* p,int c,int sub) {
    const double value=subcell_average(p+c,v.n*v.n*v.n,sub);
    const double theta=v.fv.reference_scale?v.fv.reference_scale[v.fv.index[c]]:1;
    return theta==1 ? value : ::fma(theta,value-p[c],p[c]);
}
UNITIGER_HD inline double subcell_reference(const octree_rhs_input& v,int c,int sub) {
    return v.eq_energy ? subcell_reference_value(v,v.eq_energy,c,sub)
        : subcell_reference_value(v,v.p_eq,c,sub)/(v.gamma-1);
}

// Both DG and FV cells obtain the same oriented face flux. The HLLC normal
// momentum component excludes the common hydrostatic traction, each cell
// restores its own (1-rho_bar/rhoeq_bar) factor upon integrating the flux.
UNITIGER_HD inline void subcell_flux(const subcell_trace& l,const subcell_trace& r,int axis,
        double gamma,bool gravity,bool mass_only,double four_pi_G,double* f,double& pe,bool has_reference=true,
        bool dual=false,double sw1=0.001) {
    if (gravity && has_reference) {
        equilibrium_hllc(l.u,r.u,l.reference,r.reference,axis,gamma,1.0,f);
        pe=(gamma-1)*equilibrium_face_pressure(l.reference,r.reference);
    } else {
        if (dual) dual_hllc(l.u,r.u,axis,gamma,sw1,f);
        else hllc(l.u,r.u,axis,gamma,f);
        pe=0;
    }
    if (gravity && !mass_only) {
        const double g=r.g+(r.phi-l.phi),gd=r.gdot+(r.dot-l.dot);
        f[4]+=gravity_energy_flux(f[0],l.phi,g,l.dot,gd,four_pi_G);
    }
}
UNITIGER_HD inline void subcell_gas_trace(const octree_rhs_input& v,int c,int id,int sub,
        const double* xyz,subcell_trace& t) {
    const int cells=v.n*v.n*v.n,stride=fields+int(v.dual_energy);
    if (id>=0) {
        const auto* state=v.fv.conserved+id*stride*subcells_per_cell;
        for (int f=0;f<4;++f) t.u[f]=state[f*subcells_per_cell+sub];
        t.u[4]=compact_thermal(v.fv,id,stride)[sub];
        if (v.dual_energy) t.u[5]=state[5*subcells_per_cell+sub];
        if (!v.euler_only && v.has_reference) t.reference=subcell_reference(v,c,sub);
    } else {
        for (int f=0;f<stride;++f)
            t.u[f]=subcell_point(f==4 ? v.energy : v.gas+f*modes*cells,cells,c,xyz);
        if (!v.euler_only && v.has_reference) t.reference=v.eq_energy ? subcell_point(v.eq_energy,cells,c,xyz)
            : subcell_point(v.p_eq,cells,c,xyz)/(v.gamma-1);
    }
}
UNITIGER_HD inline void subcell_gravity_trace(const octree_rhs_input& v,int c,int axis,
        const double* x,subcell_trace& t) {
    const int cells=v.n*v.n*v.n,off=axis*modes*cells;
    t.phi=subcell_point(v.phi,cells,c,x);t.dot=subcell_point(v.phi_dot,cells,c,x);
    t.g=subcell_point(v.g+off,cells,c,x);t.gdot=subcell_point(v.g_dot+off,cells,c,x);
}

// Each retained subcell accumulates its six interior-oriented FV fluxes.
// These traces share one potential polynomial on both sides and need no jump
// penalty. Momentum uses the volume average of the perturbation acceleration.
UNITIGER_HD inline void subcell_internal(const octree_rhs_input& v,int id,int sub) {
    const int c=v.fv.selected[id],stride[]={49,7,1},at[]={sub/49,sub/7%7,sub%7};
    const int cells=v.n*v.n*v.n, span=modes*cells;
    const bool gravity=!v.euler_only,mass_only=gravity && !v.phi_dot;
    const int block_fields=fields+int(v.dual_energy),nf=mass_only?1:block_fields;
    const double inv_dx=subcell_width/v.dx;
    double rhs[fields+1]{},xyz[3];
    for (int d=0;d<3;++d) xyz[d]=(2*at[d]+1-subcell_width)/double(subcell_width);
    subcell_trace self;
    subcell_gas_trace(v,c,id,sub,xyz,self);
    const double ratio=gravity && v.has_reference && !mass_only ? self.u[0]/subcell_reference_value(v,v.rho_eq,c,sub) : 1;
    for (int axis=0;axis<3;++axis) {
        const double center=xyz[axis];
        for (int high=0;high<2;++high) {
            const int sign=high?1:-1,adj=at[axis]+sign;
            if (adj<0 || adj>=subcell_width) continue;
            xyz[axis]=(2*(at[axis]+high)-subcell_width)/double(subcell_width);
            subcell_trace other;
            subcell_gas_trace(v,c,id,sub+sign*stride[axis],xyz,other);
            if (gravity && !mass_only) {
                subcell_gravity_trace(v,c,axis,xyz,self);
                other.phi=self.phi;other.dot=self.dot;other.g=self.g;other.gdot=self.gdot;
            }
            double flux[fields+1],pe;
            subcell_flux(high?self:other,high?other:self,axis,v.gamma,gravity,mass_only,
                v.four_pi_G,flux,pe,v.has_reference,v.dual_energy,v.dual_energy_sw1);
            if (!mass_only && v.has_reference) flux[axis+1]+=(1-ratio)*pe;
            for (int f=0;f<nf;++f) rhs[f]-=sign*inv_dx*flux[f];
        }
        if (gravity && !mass_only)
            rhs[axis+1]-=self.u[0]*subcell_average((v.has_reference?v.delta_g:v.g)+axis*span+c,cells,sub);
        xyz[axis]=center;
    }
    for (int f=0;f<nf;++f) v.fv.rhs[(id*block_fields+f)*subcells_per_cell+sub]=rhs[f];
}
struct hybrid_face {
    int self,other,id,other_id,side,axis,panel,ij,child,n;
    bool wall,external;
    const double *ghost,*fv;
    UNITIGER_HD bool active() const {return id>=0 || other_id>=0;}
};
UNITIGER_HD inline hybrid_face subcell_interface(const octree_rhs_input& v,int cell,int side,int child=-1) {
    const int n=v.n,axis=side/2,t=(axis+1)%3,b=(axis+2)%3;
    const int stride[]={n*n,n,1},at[]={cell/n/n,cell/n%n,cell%n};
    const bool high=side&1,on_face=at[axis]==(high?n-1:0);
    const bool ext=on_face && !v.periodic;
    const int other=on_face ? cell+(high ? 1-n:n-1)*stride[axis] : cell+(high?1:-1)*stride[axis];
    int panel=0,ij=at[t]*n+at[b];
    if (child>=0) ij=mortar_cell(ij,child,n,panel);
    const int self_id=v.fv.index?v.fv.index[cell]:-1;
    const int neighbor_id=ext ? (v.fv_index[side] ? v.fv_index[side][panel*n*n+ij] : -1)
        : (v.fv.index ? v.fv.index[other] : -1);
    const auto* ghost=v.ghost[side];
    return {cell,other,self_id,neighbor_id,side,axis,panel,ij,child,n,ext && !ghost,ext,
        ghost ? ghost+panel*v.trace_slots*face_modes*n*n : nullptr,
        neighbor_id>=0 && ext ? v.fv_face[side]+neighbor_id*(fields+int(v.has_reference || v.dual_energy))*subcell_face : nullptr};
}

UNITIGER_HD inline double halo_subface(const double* p,int slot,int ij,int n,int i,int j) {
    const int area=n*n;
    const auto* data=p+slot*face_modes*area+ij;
    double result=data[0];
    for (int a=0;a<4;++a) for (int b=0;a+b<4;++b) if (a || b)
        result+=data[face_mode(a,b)*area]*subcell_basis(a,i)*subcell_basis(b,j);
    return result;
}
UNITIGER_HD inline int subcell_face_id(int axis,bool high,int i,int j,int child) {
    const int stride[]={49,7,1};
    if (child>=0) {i=(i+7*(child/2))/2;j=(j+7*(child%2))/2;}
    return (high?6:0)*stride[axis]+i*stride[(axis+1)%3]+j*stride[(axis+2)%3];
}
UNITIGER_HD inline subcell_trace hybrid_trace(const octree_rhs_input& v,const hybrid_face& face,
        bool neighbor,int bin) {
    const bool ext=neighbor && face.external,high=bool(face.side&1)^neighbor;
    const int i=bin/7,j=bin%7,child=neighbor?-1:face.child,n=v.n,cells=n*n*n;
    const int c=neighbor ? face.other : face.self,id=neighbor ? face.other_id : face.id;
    const int sub=subcell_face_id(face.axis,high,i,j,child);
    const auto val=[&](int slot,const double* modal) {
        return ext ? halo_subface(face.ghost,slot,face.ij,n,i,j)
            : modal_subface(modal,cells,c,face.axis,high,i,j,child);
    };
    subcell_trace q;
    const int stride=fields+int(v.dual_energy);
    for (int f=0;f<stride;++f) {
        if (ext && id>=0) q.u[f]=face.fv[f*49+bin];
        else if (id>=0) q.u[f]=f==4 ? compact_thermal(v.fv,id,stride)[sub] :
            v.fv.conserved[(id*stride+f)*subcells_per_cell+sub];
        else q.u[f]=val(f,f==4 ? v.energy : v.gas+f*modes*cells);
    }
    if (!v.euler_only) {
        if (!v.has_reference) q.reference=0;
        else if (ext && id>=0) q.reference=face.fv[5*49+bin];
        else if (id>=0) q.reference=subcell_reference(v,c,sub);
        else q.reference=v.eq_energy ? val(5,v.eq_energy) : val(5,v.p_eq)/(v.gamma-1);
        if (v.phi_dot) {
            const int off=face.axis*modes*cells;
            q.phi=val(6,v.phi);q.g=val(7,v.g+off);
            q.dot=val(8,v.phi_dot);q.gdot=val(9,v.g_dot+off);
        }
    }
    return q;
}
UNITIGER_HD inline double hybrid_ratio(const octree_rhs_input& v,const hybrid_face& face,int bin) {
    if (v.euler_only || !v.has_reference || !v.phi_dot) return 1;
    if (face.id<0) return v.gas[face.self]/v.rho_eq[face.self];
    const int sub=subcell_face_id(face.axis,face.side&1,bin/7,bin%7,face.child);
    return v.fv.conserved[(face.id*fields)*subcells_per_cell+sub]/
        subcell_reference_value(v,v.rho_eq,face.self,sub);
}
// Each of the 49 pieces carries one first-order numerical flux. A DG cell
// tests this constant against the exact average of its P3 trace on that piece.
UNITIGER_HD inline void hybrid_flux(const octree_rhs_input& v,const hybrid_face& face,int bin,
        double* flux,double& traction) {
    const bool high=face.side&1,gravity=!v.euler_only,mass_only=gravity&&!v.phi_dot;
    const auto inside=hybrid_trace(v,face,false,bin);
    if (face.wall) {
        if (v.outflow) {
            if (v.dual_energy) dual_diode_flux(inside.u,face.axis,high,v.gamma,v.dual_energy_sw1,flux);
            else diode_flux(inside.u,face.axis,high,v.gamma,flux);
        }
        else {
            double reflected[fields+1];
            for (int f=0;f<fields+int(v.dual_energy);++f) reflected[f]=inside.u[f];
            reflected[face.axis+1]=-reflected[face.axis+1];
            if (gravity && v.has_reference) equilibrium_hllc(high?inside.u:reflected,high?reflected:inside.u,
                inside.reference,inside.reference,face.axis,v.gamma,0.0,flux);
            else if (v.dual_energy) {
                dual_hllc(high?inside.u:reflected,high?reflected:inside.u,face.axis,v.gamma,v.dual_energy_sw1,flux);
                flux[5]=0;
            } else hllc(high?inside.u:reflected,high?reflected:inside.u,face.axis,v.gamma,flux);
            flux[0]=flux[4]=0;
        }
        traction=gravity && v.has_reference ? (v.gamma-1)*inside.reference : 0;
        if (gravity && !mass_only) {
            double phi=inside.phi,dot=inside.dot,g=inside.g,gd=inside.gdot;
            if (const auto* wall=v.wall_phi[face.side]) {
                phi=halo_subface(wall,0,face.ij,v.n,bin/7,bin%7);
                dot=halo_subface(wall,1,face.ij,v.n,bin/7,bin%7);
                g+=(high?1:-1)*(phi-inside.phi);gd+=(high?1:-1)*(dot-inside.dot);
            }
            flux[4]+=gravity_energy_flux(flux[0],phi,g,dot,gd,v.four_pi_G);
            if (!v.has_reference) return;
            if (v.outflow) {
                const double mom=inside.u[face.axis+1],adv=(high?mom:-mom)<0 ? 0 : mom*mom/inside.u[0];
                flux[face.axis+1]=adv+pressure_perturbation(inside.u,inside.reference,v.gamma)
                    +(1-hybrid_ratio(v,face,bin))*traction;
            } else flux[face.axis+1]-=hybrid_ratio(v,face,bin)*traction;
        }
    } else {
        const auto outside=hybrid_trace(v,face,true,bin);
        subcell_flux(high?inside:outside,high?outside:inside,face.axis,v.gamma,gravity,mass_only,v.four_pi_G,
            flux,traction,v.has_reference,v.dual_energy,v.dual_energy_sw1);
        if (gravity && v.has_reference && !mass_only) flux[face.axis+1]+=(1-hybrid_ratio(v,face,bin))*traction;
    }
}
UNITIGER_HD inline void hybrid_lift_dg(const octree_rhs_input& v,const hybrid_face& face,
        const double* flux,int f,int m,double* rhs) {
    double moment=0;
    for (int bin=0;bin<49;++bin)
        moment+=flux[bin]*fv_test(m,face.axis,face.side&1,bin/7,bin%7,face.child);
    const double sign=(face.side&1)?-1:1;
    const double area=face.child<0 ? 1 : 0.25;
    rhs[(f*modes+m)*v.n*v.n*v.n+face.self]+=sign*area*inv_mass(m)*moment/(49*v.dx);
}
UNITIGER_HD inline void hybrid_lift_fv(const octree_rhs_input& v,const hybrid_face& face,
        const double* flux,int f,int bin) {
    int begin_i=bin/7,begin_j=bin%7,end_i=begin_i+1,end_j=begin_j+1;
    if (face.child>=0) {
        begin_i=2*begin_i-7*(face.child/2);begin_j=2*begin_j-7*(face.child%2);
        end_i=begin_i+2;end_j=begin_j+2;
    }
    double sum=0;
    for (int i=begin_i;i<end_i;++i) if (i>=0 && i<7)
        for (int j=begin_j;j<end_j;++j) if (j>=0 && j<7) sum+=flux[i*7+j];
    const double sign=(face.side&1)?-1:1,area=face.child<0 ? 1 : 0.25;
    const int sub=subcell_face_id(face.axis,face.side&1,bin/7,bin%7,-1);
    v.fv.rhs[(face.id*(fields+int(v.dual_energy))+f)*subcells_per_cell+sub]+=sign*7*area/v.dx*sum;
}

}

// Distributed under the Boost Software License, Version 1.0.
#pragma once
#include "octotiger/unitiger/pan_dg_oe.hpp"
#include "octotiger/unitiger/pan_mortar.hpp"

namespace octotiger::pan_dg {
struct oe_faces {
    const double* ghost[6];
    double inverse[fields];
    bool finer[6]{};
    bool outflow=false;
};

// One face evaluation scores every normal/tangential derivative through P3.
// The exterior polynomial at a reflecting wall has mirrored coordinates and
// the opposite normal momentum. At interior block boundaries it is exchanged.
UNITIGER_HD inline void oe_face(const double* perturb,const oe_faces& faces,int n,
        int axis,int face,double* scores) {
    const int plane=face/(n*n), ij=face%(n*n);
    const int stride[]={n*n,n,1};
    const int tangent=(axis+1)%3, bitangent=(axis+2)%3;
    const int base=(ij/n)*stride[tangent]+(ij%n)*stride[bitangent];
    const int count=n*n*n;
    const bool lower=plane==0, upper=plane==n;
    const auto* left_ghost=faces.ghost[axis*2];
    const auto* right_ghost=faces.ghost[axis*2+1];
    const double* left=perturb+base+(lower ? 0 : plane-1)*stride[axis];
    const double* right=perturb+base+(upper ? n-1 : plane)*stride[axis];
    const int side=axis*2+int(upper);
    if ((lower || upper) && faces.finer[side]) {
        const int area=n*n;
        for (int k=0;k<4;++k) scores[k]=0;
        for (int f=0;f<fields;++f) if (faces.inverse[f]!=0) {
            double integrated[4]{};
            const double* coarse=(upper ? left : right)+f*modes*count;
            for (int child=0;child<4;++child) {
                int half[3],panel;
                half[axis]=upper;
                half[tangent]=child/2;
                half[bitangent]=child%2;
                double restricted[modes];
                subdivide_volume(coarse,count,half,restricted,1);
                const int id=mortar_cell(ij,child,n,panel);
                const double* fine=faces.ghost[side]+(panel*fields+f)*modes*area+id;
                field_jump(upper?restricted:fine,upper?1:area,upper?fine:restricted,upper?area:1,
                    axis,f,false,false,integrated);
            }
            for (int k=0;k<4;++k)
                scores[k]=::fmax(scores[k],0.25*(1<<k)*oe_scale(k)*faces.inverse[f]*integrated[k]);
        }
        return;
    }
    if (faces.outflow && ((lower && !left_ghost)||(upper && !right_ghost))) {
        for (int k=0;k<4;++k) scores[k]=0;
        return;
    }
    if (lower && left_ghost) left=left_ghost+ij;
    if (upper && right_ghost) right=right_ghost+ij;
    face_sigma_strided(left,lower && left_ghost ? n*n : count,
        right,upper && right_ghost ? n*n : count,axis,faces.inverse,scores,
        lower && !left_ghost,upper && !right_ghost);
}

// Each cell owns its accumulation. Store exp(-dt*rate)-1 so applying the
// filter loses no bits on a stationary reference, where perturbation is zero.
UNITIGER_HD inline void oe_accumulate(double* corrections,const double* scores,
        const double* wave,int n,int axis,int cell,double dt_over_dx) {
    const int coords[]={cell/(n*n),cell/n%n,cell%n};
    const int tangential=coords[(axis+1)%3]*n+coords[(axis+2)%3];
    const int face=coords[axis]*n*n+tangential, count=n*n*n;
    const double* lo=scores+4*face;
    const double* hi=scores+4*(face+n*n);
    const double weight=dt_over_dx*wave[axis*count+cell];
    double sum=lo[0]+hi[0];
    for (int d=0;d<3;++d) {
        sum+=lo[d+1]+hi[d+1];
        double& correction=corrections[d*count+cell];
        const double rate=(axis ? correction : 0.0)+weight*sum;
        correction=axis==2 ? ::expm1(-rate) : rate;
    }
}
void octree_oe_factors_cuda(const double* perturb,const oe_faces&,const double* wave,
    int n,double dt_over_dx,double* corrections);
}

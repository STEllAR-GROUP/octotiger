// Distributed under the Boost Software License, Version 1.0.
#pragma once
#include "octotiger/options.hpp"

// The modal equilibrium is projected from the initial problem. Save its
// parameters once on the master file so a restart can reproduce it on any
// decomposition without storing two additional P3 fields on every leaf.
template<class Visitor>
void visit_pan_model(options& o,Visitor&& visit) {
    switch (o.problem) {
    case STAR:
        visit("star_xcenter",o.star_xcenter);
        visit("star_ycenter",o.star_ycenter);
        visit("star_zcenter",o.star_zcenter);
        visit("star_rmax",o.star_rmax);
        visit("star_alpha",o.star_alpha);
        visit("star_rho_center",o.star_rho_center);
        visit("star_rho_out",o.star_rho_out);
        visit("star_egas_out",o.star_egas_out);
        visit("star_dr",o.star_dr);
        visit("star_n",o.star_n);
        break;
    case SOD:
        visit("sod_rhol",o.sod_rhol);
        visit("sod_rhor",o.sod_rhor);
        visit("sod_pl",o.sod_pl);
        visit("sod_pr",o.sod_pr);
        visit("sod_theta",o.sod_theta);
        visit("sod_phi",o.sod_phi);
        visit("sod_gamma",o.sod_gamma);
        break;
    case BLAST:
        visit("eblast0",o.eblast0);
        break;
    case SOLID_SPHERE:
        visit("solid_sphere_xcenter",o.solid_sphere_xcenter);
        visit("solid_sphere_ycenter",o.solid_sphere_ycenter);
        visit("solid_sphere_zcenter",o.solid_sphere_zcenter);
        visit("solid_sphere_radius",o.solid_sphere_radius);
        visit("solid_sphere_mass",o.solid_sphere_mass);
        visit("solid_sphere_rho_min",o.solid_sphere_rho_min);
        break;
    default:
        break;
    }
}

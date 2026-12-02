#include "octotiger/unitiger/mms_solver.hpp"
#include "unitiger_revision.hpp"
#include <cstdio>
#include <string_view>

int main(int argc,char** argv) {
    if (argc != 3) return 2;
    using namespace unitiger_mms;
    using unitiger_reconstruction::scheme;
    using unitiger_reconstruction::hllc_layout;
    using unitiger_time::integrator;
    using unitiger_riemann::solver;
    const std::string_view eos_arg=argv[1], recon_arg=argv[2];
    if ((eos_arg!="wd" && eos_arg!="ipr") ||
        (recon_arg!="legacy" && recon_arg!="weno3" && recon_arg!="weno4")) return 2;
    const material eos=eos_arg=="wd" ? material::wd : material::ipr;
    const auto recon=unitiger_reconstruction::parse_scheme(argv[2]);
    const auto time_method=recon==scheme::weno4 ? integrator::rk4 : integrator::rk3;
    const auto flux=recon==scheme::legacy ? solver::legacy : solver::hllc;
    const auto simd=unitiger_reconstruction::resolve_simd(recon,0,hllc_layout::automatic);
    const auto row=run_grid(8,1.0,flux,recon,time_method,simd,eos);
    if (row.n!=8 || row.final_time!=1. || row.steps<=0 || !(row.seconds>=row.hydro_seconds && row.hydro_seconds>0.)) return 1;
    std::printf("BLOCK8 %s %s %s %s %s %d %s %d %.17g %.17g %.17g %llu %llu %.17g\n",
        UNITIGER_GIT_REVISION,argv[1],argv[2],unitiger_time::name(time_method),unitiger_riemann::name(flux),
        simd.width,unitiger_reconstruction::name(simd.layout),row.steps,row.final_time,row.hydro_seconds,row.seconds,
        (unsigned long long)row.fallbacks.hll,(unsigned long long)row.fallbacks.exact,row.errors[0].l1);
}

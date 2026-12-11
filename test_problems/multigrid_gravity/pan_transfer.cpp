// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/gravity/pan_transfer.hpp"
#include <cmath>
#include <stdexcept>

int main() {
    using namespace octotiger::pan_dg;
    for (int m=0;m<modes;++m) {
        double parent[modes]{}, roundtrip[modes]{}, mean=0;
        parent[m]=1;
        for (int oct=0;oct<8;++oct) {
            double child[modes]{};
            transfer_cell<true>(oct,parent,1,child,1);
            mean+=0.125*child[0];
            for (int i=0;i<nq;++i) for (int j=0;j<nq;++j) for (int k=0;k<nq;++k) {
                const double x=node(i),y=node(j),z=node(k);
                double v=0;
                for (int n=0;n<modes;++n) v+=child[n]*basis(n,x,y,z);
                const double expected=basis(m,0.5*(x+2*(oct&1)-1),
                    0.5*(y+2*((oct>>1)&1)-1),0.5*(z+2*((oct>>2)&1)-1));
                if (std::abs(v-expected)>1e-14) throw std::runtime_error("P3 child evaluation");
            }
            transfer_cell<false>(oct,child,1,roundtrip,1);
        }
        if (mean!=parent[0]) throw std::runtime_error("P3 refinement lost the mean");
        for (int n=0;n<modes;++n)
            if (std::abs(roundtrip[n]-parent[n])>1e-14) throw std::runtime_error("P3 L2 restriction");
    }
}

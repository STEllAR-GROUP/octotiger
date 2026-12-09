#pragma once
#include <algorithm>
#include <array>
#include <limits>
#include <vector>

namespace octotiger::hanawa {
template<int n>
struct mass_faces {
    // One ghost in each direction, including the extra normal high face.
    static constexpr int width = n+3, storage = width*width*width;
    static constexpr int plane_size = n*n + 2*n*(n+1);
    static constexpr int index(int i, int j, int k) {
        return ((i+1)*width+j+1)*width+k+1;
    }
    static constexpr int physical_index(const int* q) {
        return (q[0]*(n+1)+q[1])*(n+1)+q[2];
    }

    template<class F>
    static void plane(int axis, int d, int normal, F visit) {
        int q[3];
        q[axis] = normal;
        const int a = (axis+1)%3, b = (axis+2)%3;
        for (q[a]=0; q[a]<n+(a==d); ++q[a])
            for (q[b]=0; q[b]<n+(b==d); ++q[b]) visit(q);
    }

    static std::vector<double> send(const double* const flux[3], int face) {
        const int axis = face/2;
        std::vector<double> data;
        data.reserve(plane_size);
        for (int d=0; d<3; ++d) {
            const int normal = face%2 ? n-1 : int(axis==d);
            plane(axis,d,normal,[&](const int* q) {
                data.push_back(flux[d][physical_index(q)]);
            });
        }
        return data;
    }

    static void pack(int d, const double* flux, const std::array<std::vector<double>,6>& halo,
            double* out) {
#ifndef NDEBUG
        std::fill_n(out, storage, std::numeric_limits<double>::signaling_NaN());
#endif
        for (int i=0; i<n+(d==0); ++i)
            for (int j=0; j<n+(d==1); ++j)
                std::copy_n(flux+(i*(n+1)+j)*(n+1), n+(d==2), out+index(i,j,0));
        for (int face=0; face<6; ++face) {
            const int axis=face/2;
            const int last=n-1+(axis==d), sign=face%2 ? 1 : -1;
            const int edge=face%2 ? last : 0;
            int offset = d*n*(n+1) - (axis<d ? n : 0);
            const int s = sign*(axis==0 ? (n+1)*(n+1) : axis==1 ? n+1 : 1);
            plane(axis,d,edge,[&](int* q) {
                const double* p=flux+physical_index(q);
                q[axis]+=sign;
                double& value=out[index(q[0],q[1],q[2])];
                q[axis]-=sign;
                if (!halo[face].empty()) value=halo[face][offset++];
                // Physical and resolution-change boundaries have no same-mesh
                // exterior face. Extend the local, already refluxed surface
                // averages one spacing with the cubic one-sided interpolant.
                else if constexpr (n>=4) value=4*(p[0]+p[-2*s])-6*p[-s]-p[-3*s];
                else if constexpr (n>=2) value=2*p[0]-p[-s];
                else value=p[0];
            });
        }
    }
};
} // namespace octotiger::hanawa

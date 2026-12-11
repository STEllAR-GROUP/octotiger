// Distributed under the Boost Software License, Version 1.0.
#pragma once
#include "octotiger/gravity/pan_ldg_octree.hpp"
#include "octotiger/unitiger/pan_dg.hpp"

#include <map>
#include <numeric>

namespace octotiger::pan_dg {
// Bramble-Pasciak-Xu additive multigrid. Continuous trilinear functions
// belong to the complete DG P3 space. On this subspace LDG's jumps vanish
// and its bilinear form is exactly the usual integral of grad(u).grad(v).
// BPX inverts the diagonal of that Galerkin stiffness on every dyadic grid.
class ldg_multilevel {
    using key=std::array<int,4>; // level and x,y,z in that level's grid
    struct leaf { std::size_t index; double volume; std::vector<int> vertex; };
    struct level { int begin,end; double inverse_diagonal; };
    struct transfer { int begin,end; double weight; };
    struct plan {
        std::vector<int> count,offset,index;
        std::unique_ptr<double[]> values;
        explicit plan(int size): count(size,0),offset(size+1) {}
        void finalize() {
            offset.front()=0;
            std::partial_sum(count.begin(),count.end(),offset.begin()+1);
            index.resize(offset.back());
            values=allocate_field(index.size());
        }
    };
    std::vector<leaf> leaves_;
    std::vector<level> levels_;
    std::vector<transfer> transfers_;
    std::vector<int> parents_, hanging_;
    plan send_,receive_;
    MPI_Comm comm_;
    int n_,ranks_;
    std::unique_ptr<double[]> nodes_;

    static int comm_size(MPI_Comm comm) { int size; MPI_Comm_size(comm,&size); return size; }
    static constexpr int q1_modes[8]={0,1,2,5,3,6,8,14};
    // Tensor transforms between reference cube corner values and coefficients
    // of 1,x,y,xy,z,xz,yz,xyz. Normalization is applied by the caller.
    static void corners(double v[8],bool to_corners) {
        for (int bit: {1,2,4}) for (int a=0;a<8;++a) if (!(a&bit)) {
            const double lo=v[a],hi=v[a+bit];
            v[a]=to_corners ? lo-hi : lo+hi;
            v[a+bit]=to_corners ? lo+hi : hi-lo;
        }
    }
    void assemble_shared() {
        if (ranks_==1) return;
        for (std::size_t i=0;i<send_.index.size();++i)
            send_.values[i]=nodes_[send_.index[i]];
        MPI_Alltoallv(send_.values.get(),send_.count.data(),send_.offset.data(),MPI_DOUBLE,
            receive_.values.get(),receive_.count.data(),receive_.offset.data(),MPI_DOUBLE,comm_);
        for (std::size_t i=0;i<receive_.index.size();++i)
            nodes_[receive_.index[i]]+=receive_.values[i];
        for (std::size_t i=0;i<receive_.index.size();++i)
            receive_.values[i]=nodes_[receive_.index[i]];
        MPI_Alltoallv(receive_.values.get(),receive_.count.data(),receive_.offset.data(),MPI_DOUBLE,
            send_.values.get(),send_.count.data(),send_.offset.data(),MPI_DOUBLE,comm_);
        for (std::size_t i=0;i<send_.index.size();++i)
            nodes_[send_.index[i]]=send_.values[i];
    }
public:
    ldg_multilevel(MPI_Comm comm,const pan_exchange& mesh,int n,double dx,int depth,const std::vector<std::array<int,3>>& xyz,
            const std::vector<multigrid::mesh_block>& blocks)
      :send_(comm_size(comm)),receive_(comm_size(comm)),comm_(comm),n_(n),ranks_(comm_size(comm)) {
        const int width=n*(1<<depth);
        std::map<key,int> ids;
        std::vector<key> points(1); // zero is the homogeneous boundary index
        auto vertex=[&](key k,int grid) {
            for (int t=1;t<=3;++t) if (k[t]==0 || k[t]==grid) return 0;
            const auto inserted=ids.emplace(k,int(points.size()));
            if (inserted.second) points.push_back(k);
            return inserted.first->second;
        };
        int begin=1;
        for (int grid=width,l=0,scale=1;;grid/=2,++l,scale*=2) {
            for (std::size_t b=0;b<blocks.size();++b) if (!blocks[b].refined && depth-mesh.level(b)==l) {
                leaves_.push_back({b,std::ldexp(1.,3*l),{}});
                auto& v=leaves_.back().vertex;
                v.reserve(std::size_t(n+1)*(n+1)*(n+1));
                for (int i=0;i<=n;++i) for (int j=0;j<=n;++j) for (int k=0;k<=n;++k)
                    v.push_back(vertex({l,xyz[b][0]*n+i,xyz[b][1]*n+j,xyz[b][2]*n+k},grid));
            }
            const int end=int(points.size());
            // The 3D Q1 diagonal is (8/3)*H; DG's mass inner product is
            // normalized by fine cell volume, so invert (8/3)*H/dx^3.
            levels_.push_back({begin,end,0.375*dx*dx/scale});
            if (grid<=2 || grid%2) break;
            for (int i=begin;i<end;++i) {
                const key fine=points[i];
                const int first=int(parents_.size());
                const int a=fine[1]&1,b=fine[2]&1,c=fine[3]&1;
                for (int x=0;x<=a;++x) for (int y=0;y<=b;++y) for (int z=0;z<=c;++z) {
                    int id=vertex({l+1,fine[1]/2+x,fine[2]/2+y,fine[3]/2+z},grid/2);
                    if (id) parents_.push_back(id);
                }
                transfers_.push_back({first,int(parents_.size()),1.0/((a+1)*(b+1)*(c+1))});
            }
            begin=end;
        }
        nodes_=allocate_field(points.size());
        // A level's trilinear correction vanishes at the edge of its
        // refined subdomain. Such vertices still restrict to, and
        // interpolate from, the coarser space. This enforces continuity
        // even on hanging edges and corners shared by multiple ranks.
        int rank;
        MPI_Comm_rank(comm,&rank);
        std::vector<int> owners(points.size(),rank);
        for (std::size_t i=1;i<points.size();++i) {
            const auto& v=points[i];
            const int factor=1<<v[0];
            const std::array<int,3> below{(v[1]*factor-1)/n,(v[2]*factor-1)/n,(v[3]*factor-1)/n};
            const std::array<int,3> above{v[1]*factor/n,v[2]*factor/n,v[3]*factor/n};
            const auto first=mesh.owner_level_at(below);
            bool active=first.second>=depth-v[0];
            if (below!=above && v[0]<depth) {
                for (int x=below[0];active && x<=above[0];++x)
                    for (int y=below[1];active && y<=above[1];++y)
                        for (int z=below[2];active && z<=above[2];++z)
                            active=mesh.owner_level_at({x,y,z}).second>=depth-v[0];
            }
            if (!active) { hanging_.push_back(int(i)); continue; }
            owners[i]=first.first;
            if (first.first!=rank) ++send_.count[first.first];
        }
        if (ranks_==1) return;
        MPI_Alltoall(send_.count.data(),1,MPI_INT,receive_.count.data(),1,MPI_INT,comm);
        send_.finalize(); receive_.finalize();
        std::vector<key> requests(send_.index.size()),incoming(receive_.index.size());
        auto cursor=send_.offset;
        for (std::size_t i=1;i<points.size();++i) {
            int r=owners[i];
            if (r==rank) continue;
            int j=cursor[r]++;
            requests[j]=points[i]; send_.index[j]=int(i);
        }
        MPI_Datatype point_type;
        MPI_Type_contiguous(4,MPI_INT,&point_type);
        MPI_Type_commit(&point_type);
        MPI_Alltoallv(requests.data(),send_.count.data(),send_.offset.data(),point_type,
            incoming.data(),receive_.count.data(),receive_.offset.data(),point_type,comm);
        MPI_Type_free(&point_type);
        for (std::size_t i=0;i<incoming.size();++i) receive_.index[i]=ids.at(incoming[i]);
    }

    // Accumulate the multigrid correction into the modal Jacobi correction.
    void add(const std::vector<double*>& residual,const std::vector<double*>& result) {
        const int n=n_,pitch=n+1, stride[3]={pitch*pitch,pitch,1};
        const std::size_t cells=std::size_t(n)*n*n;
        std::fill_n(nodes_.get(),levels_.back().end,0.);
        auto transfer_leaf=[&](const leaf& leaf,bool restrict) {
            const double* r=residual[leaf.index];
            double* z=result[leaf.index];
            std::size_t cell=0;
            for (int i=0;i<n;++i) for (int j=0;j<n;++j) for (int k=0;k<n;++k,++cell) {
                const auto* vertex=leaf.vertex.data()+(i*pitch+j)*pitch+k;
                double v[8];
                if (restrict) {
                    for (int q=0;q<8;++q) {
                        const int m=q1_modes[q];
                        v[q]=r[m*cells+cell]*(leaf.volume*0.125/inv_mass(m));
                    }
                    corners(v,true);
                }
                for (int q=0;q<8;++q) {
                    int id=vertex[(q&1)*stride[0]+((q>>1)&1)*stride[1]+(q>>2)];
                    if (restrict) nodes_[id]+=v[q];
                    else v[q]=nodes_[id];
                }
                if (!restrict) {
                    corners(v,false);
                    for (int q=0;q<8;++q) z[q1_modes[q]*cells+cell]+=0.125*v[q];
                }
            }
        };
        for (const auto& leaf:leaves_) transfer_leaf(leaf,true);
        // Restrict rank-local contributions on every grid before assembly;
        // all levels travel together, with one scalar per shared unknown.
        for (std::size_t i=0;i<transfers_.size();++i) {
            const auto& t=transfers_[i];
            const double load=t.weight*nodes_[i+1];
            for (int j=t.begin;j<t.end;++j) nodes_[parents_[j]]+=load;
        }
        assemble_shared();
        for (const auto& l:levels_) for (int i=l.begin;i<l.end;++i) nodes_[i]*=l.inverse_diagonal;
        for (int i:hanging_) nodes_[i]=0.0;
        for (std::size_t i=transfers_.size();i>0;--i) {
            const auto& t=transfers_[i-1];
            double sum=0;
            for (int j=t.begin;j<t.end;++j) sum+=nodes_[parents_[j]];
            nodes_[i]+=t.weight*sum;
        }
        nodes_[0]=0;
        for (const auto& leaf:leaves_) transfer_leaf(leaf,false);
    }
};
}

// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/gravity/pan_exchange.hpp"
#include "octotiger/unitiger/pan_dg.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <tuple>

namespace octotiger::pan_dg {
namespace {
using position = std::int64_t;
struct face { std::size_t node; int side; };
struct copy_face { face source, destination; };
struct extent { position first, end; int rank; };

// A full subtree of height l has 1+8+...+8^l nodes. Morton preorder
// counts the parent itself before counting the preceding child subtrees.
position leaf_position(const std::array<int,3>& x,int level,position tree_size) {
    position pos=0;
    for (int bit=level-1; bit>=0; --bit) {
        tree_size=(tree_size-1)/8;
        int child=0;
        for (int d=0; d<3; ++d) child |= ((x[d]>>bit)&1)<<d;
        pos+=1+child*tree_size;
    }
    return pos;
}

struct trace_column { int count=0, mode[4]{}; };
constexpr auto columns=[] {
    std::array<std::array<trace_column,face_modes>,3> result{};
    for (int axis=0; axis<3; ++axis) for (int m=0; m<modes; ++m) {
        auto& column=result[axis][face_mode(degree(m,(axis+1)%3),degree(m,(axis+2)%3))];
        column.mode[column.count++]=m; // increasing normal degree
    }
    return result;
}();

const double* field(const octree_rhs_input& in,int slot,int normal,std::size_t span) {
    if (slot<4) return in.gas+slot*span;
    switch (slot) {
        case 4: return in.energy;
        case 5: return in.p_eq;
        case 6: return in.phi;
        case 7: return in.g+normal*span;
        case 8: return in.phi_dot;
        default: return in.g_dot+normal*span;
    }
}

// Evaluate only the normal Legendre polynomials (P_k(±1) = (±1)^k).
// The ten remaining tangential coefficients represent all face quadratures.
void pack(const octree_rhs_input& in,int side,int first,int end,int n,double* out) {
    const int axis=side/2, sign=(side&1) ? 1 : -1;
    const std::size_t area=std::size_t(n)*n, cells=area*n, stride[3]={area,std::size_t(n),1};
    const std::size_t offset=(side&1) ? (n-1)*stride[axis] : 0;
    for (int s=first; s<end; ++s) {
        const auto* src=field(in,s,axis,modes*cells);
        for (const auto& column: columns[axis]) {
            for (int i=0; i<n; ++i) for (int j=0; j<n; ++j) {
                const auto cell=offset+i*stride[(axis+1)%3]+j*stride[(axis+2)%3];
                double v=src[column.mode[0]*cells+cell];
                for (int k=1;k<column.count;++k) {
                    const double term=src[column.mode[k]*cells+cell];
                    v+=((k&1) && sign<0) ? -term : term;
                }
                *out++=v;
            }
        }
    }
}

struct remote_face {
    int peer;
    position neighbor;
    face here;
};
struct peer_transfer {
    int rank;
    std::size_t first, count;
};
struct exchange_types {
    MPI_Comm comm=MPI_COMM_NULL;
    std::array<MPI_Datatype,4> incoming{MPI_DATATYPE_NULL,MPI_DATATYPE_NULL,MPI_DATATYPE_NULL,MPI_DATATYPE_NULL};
    std::vector<MPI_Datatype> upper_gradient;
    ~exchange_types() {
        for (auto& t : upper_gradient) if (t!=MPI_DATATYPE_NULL) MPI_Type_free(&t);
        for (auto& t : incoming) if (t!=MPI_DATATYPE_NULL) MPI_Type_free(&t);
        if (comm!=MPI_COMM_NULL) MPI_Comm_free(&comm);
    }
};
}

struct pan_exchange::implementation {
    exchange_types mpi;
    int n;
    std::size_t slot_size, local_nodes;
    std::vector<copy_face> copies;
    std::vector<face> imports,exports;
    std::vector<peer_transfer> peers;
    std::unique_ptr<double[]> halos, scalar_halos, send;
    std::vector<MPI_Request> requests;

    implementation(MPI_Comm comm,const std::vector<multigrid::mesh_block>& blocks,
            const std::vector<std::array<int,3>>& locations,int level,int width)
      : n(width),slot_size(std::size_t(width)*width*face_modes),local_nodes(blocks.size()) {
        int rank,size;
        MPI_Comm_rank(comm,&rank);
        MPI_Comm_size(comm,&size);
        if (level<0 || level>20 || width<1 ||
                slot_size>std::size_t(std::numeric_limits<int>::max())/10)
            throw std::invalid_argument("invalid Pan multigrid exchange geometry");
        const position first=blocks.empty() ? 0 : blocks.front().position;
        const std::array<position,2> bounds{first,first+position(blocks.size())};
        std::vector<std::array<position,2>> ranges(size);
        if (size==1) ranges[0]=bounds;
        else MPI_Allgather(bounds.data(),2,MPI_INT64_T,ranges.data(),2,MPI_INT64_T,comm);
        std::vector<extent> owners;
        for (int r=0;r<size;++r) if (ranges[r][1]>ranges[r][0])
            owners.push_back({ranges[r][0],ranges[r][1],r});
        std::sort(owners.begin(),owners.end(),[](auto a,auto b){return a.first<b.first;});
        position tree_size=1, end=0;
        for (int l=0;l<level;++l) tree_size=1+8*tree_size;
        for (const auto& e : owners) {
            if (e.first!=end) throw std::invalid_argument("noncontiguous Pan multigrid partition");
            end=e.end;
        }
        int invalid=blocks.size()!=locations.size() || end!=tree_size;
        const int extent=1<<level;
        for (std::size_t i=0; i<blocks.size() && !invalid; ++i) {
            invalid=blocks[i].position!=first+position(i);
            if (blocks[i].refined) continue;
            for (int x: locations[i]) invalid|=x<0 || x>=extent;
            invalid|=leaf_position(locations[i],level,tree_size)!=blocks[i].position;
        }
        if (size>1) MPI_Allreduce(MPI_IN_PLACE,&invalid,1,MPI_INT,MPI_MAX,comm);
        if (invalid) throw std::invalid_argument("Pan DG requires a complete uniform octree");

        std::vector<remote_face> remotes;
        for (std::size_t i=0;i<blocks.size();++i) if (!blocks[i].refined) {
            for (int side=0;side<6;++side) {
                auto neigh=locations[i];
                neigh[side/2]+=(side&1) ? 1 : -1;
                if (neigh[side/2]<0 || neigh[side/2]>=extent) continue;
                const position pos=leaf_position(neigh,level,tree_size);
                const auto owner=std::lower_bound(owners.begin(),owners.end(),pos,
                    [](const auto& e,position p){return e.end<=p;});
                if (owner->rank==rank) copies.push_back({{std::size_t(pos-first),side^1},{i,side}});
                else remotes.push_back({owner->rank,pos,{i,side}});
            }
        }
        // Receivers and senders independently order each packet by the
        // destination's position and face. No global mesh or handshake needed.
        std::sort(remotes.begin(),remotes.end(),[](auto a,auto b) {
            return std::tie(a.peer,a.here.node,a.here.side)<std::tie(b.peer,b.here.node,b.here.side);
        });
        for (auto f: remotes) {
            if (peers.empty() || peers.back().rank!=f.peer)
                peers.push_back({f.peer,imports.size(),0});
            imports.push_back(f.here);
            ++peers.back().count;
        }
        std::sort(remotes.begin(),remotes.end(),[](auto a,auto b) {
            return std::make_tuple(a.peer,a.neighbor,a.here.side^1) <
                   std::make_tuple(b.peer,b.neighbor,b.here.side^1);
        });
        for (auto f: remotes) exports.push_back(f.here);

        const auto words=slot_size*trace_fields;
        halos=allocate_field(words*(imports.size()+copies.size()));
        for (auto p: peers) if (p.count>std::size_t(std::numeric_limits<int>::max())/(10*slot_size))
            invalid=1;
        if (size>1) {
            MPI_Allreduce(MPI_IN_PLACE,&invalid,1,MPI_INT,MPI_MAX,comm);
            if (!invalid) MPI_Comm_dup(comm,&mpi.comm);
        }
        if (invalid) throw std::length_error("Pan MPI face packet exceeds count range");
        if (imports.empty()) return;
        // One MPI element per face, strided over the preserved slots in the halo.
        for (int phase=0;phase<4;++phase) {
            MPI_Datatype contiguous;
            const int count[4]={8,2,1,10};
            MPI_Type_contiguous(int(count[phase]*slot_size),MPI_DOUBLE,&contiguous);
            MPI_Type_create_resized(contiguous,0,MPI_Aint((phase==2 ? 2*slot_size : words)*sizeof(double)),&mpi.incoming[phase]);
            MPI_Type_commit(&mpi.incoming[phase]);
            MPI_Type_free(&contiguous);
        }
        // Alternating LDG takes the gradient only from the right cell. Each
        // rank sends its lower faces and receives only its upper faces.
        for (auto p:peers) {
            std::vector<MPI_Aint> offsets;
            for (std::size_t i=p.first;i<p.first+p.count;++i) if (imports[i].side&1)
                offsets.push_back(MPI_Aint(2*(i-p.first)*slot_size*sizeof(double)));
            MPI_Datatype t=MPI_DATATYPE_NULL;
            if (!offsets.empty()) {
                MPI_Type_create_hindexed_block(int(offsets.size()),int(slot_size),offsets.data(),MPI_DOUBLE,&t);
                MPI_Type_commit(&t);
            }
            mpi.upper_gradient.push_back(t);
        }
        send=allocate_field(10*slot_size*exports.size());
        requests.resize(2*peers.size());
    }

    void fill(std::vector<octree_rhs_input>& local,int first,int end) {
        const bool scalar=(first==6 || first==7) && end==first+1;
        const bool oe=first==0 && end==10;
        if (local.size()!=local_nodes || !((first==0 && end==8) || (first==8 && end==10) || scalar || oe))
            throw std::invalid_argument("invalid Pan halo exchange");
        if (!first || first==6) for (auto& node: local) std::fill_n(node.ghost,6,nullptr);
        if (scalar && !scalar_halos)
            scalar_halos=allocate_field(2*slot_size*(copies.size()+imports.size()));
        auto* storage=scalar ? scalar_halos.get() : halos.get();
        const int offset=scalar ? first-6 : first, phase=scalar ? 2 : oe ? 3 : first!=0;
        const std::size_t words=slot_size*(scalar ? 2 : trace_fields), phase_size=slot_size*(end-first);
        auto target=[&](face f,std::size_t i) {
            double* start=storage+words*i;
            local[f.node].ghost[f.side]=start;
            return start+offset*slot_size;
        };
        auto gather=[&](face f,double* out) {
            if (!oe) { pack(local[f.node],f.side,first,end,n,out); return; }
            const int axis=f.side/2, area=n*n, stride[3]={area,n,1};
            const int edge=(f.side&1) ? (n-1)*stride[axis] : 0;
            const auto* gas=local[f.node].gas;
            for (int m=0; m<fields*modes; ++m)
                for (int i=0;i<n;++i) for (int j=0;j<n;++j)
                    *out++=gas[std::size_t(m)*area*n+edge+i*stride[(axis+1)%3]+j*stride[(axis+2)%3]];
        };
        for (std::size_t p=0;p<peers.size();++p) {
            const auto& peer=peers[p];
            const bool alternating=first==7;
            MPI_Datatype incoming=alternating ? mpi.upper_gradient[p] : mpi.incoming[phase];
            requests[2*p]=MPI_REQUEST_NULL;
            requests[2*p+1]=MPI_REQUEST_NULL;
            if (incoming!=MPI_DATATYPE_NULL)
                MPI_Irecv(storage+words*peer.first+offset*slot_size,alternating ? 1 : int(peer.count),incoming,
                    peer.rank,0,mpi.comm,&requests[2*p]);
            auto* packet=send.get()+peer.first*phase_size;
            auto* cursor=packet;
            for (std::size_t i=peer.first;i<peer.first+peer.count;++i) {
                const auto f=exports[i];
                if (!alternating || !(f.side&1)) {
                    gather(f,cursor); cursor+=phase_size;
                }
                target(imports[i],i);
            }
            if (cursor!=packet) MPI_Isend(packet,int(cursor-packet),MPI_DOUBLE,
                peer.rank,0,mpi.comm,&requests[2*p+1]);
        }
        for (std::size_t i=0;i<copies.size();++i) {
            const auto& f=copies[i];
            if (first!=7 || (f.destination.side&1)) gather(f.source,target(f.destination,imports.size()+i));
        }
        if (!requests.empty()) MPI_Waitall(int(requests.size()),requests.data(),MPI_STATUSES_IGNORE);
    }
};

pan_exchange::pan_exchange(MPI_Comm comm,const std::vector<multigrid::mesh_block>& blocks,
        const std::vector<std::array<int,3>>& locations,int level,int n)
  : impl_(std::make_unique<implementation>(comm,blocks,locations,level,n)) {}
pan_exchange::~pan_exchange()=default;
void pan_exchange::fill(std::vector<octree_rhs_input>& local,int first,int end) {
    impl_->fill(local,first,end);
}
void pan_exchange::fill_oe(std::vector<octree_rhs_input>& local) {
    impl_->fill(local,0,10);
}
}

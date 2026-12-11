// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/gravity/pan_exchange.hpp"
#include "octotiger/unitiger/pan_dg.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <tuple>
#include "octotiger/unitiger/pan_mortar.hpp"

namespace octotiger::pan_dg {
namespace {
using position = std::int64_t;
struct face { std::size_t node; int side; };
struct extent { position first, end; int rank; };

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
        case 5: return in.eq_energy ? in.eq_energy : in.p_eq;
        case 6: return in.phi;
        case 7: return in.g+normal*span;
        case 8: return in.phi_dot;
        default: return in.g_dot+normal*span;
    }
}

// Evaluate only the normal Legendre polynomials (P_k(±1) = (±1)^k).
// The ten remaining tangential coefficients represent all face quadratures.
void pack(const octree_rhs_input& in,int side,int first,int end,int n,double* out,int i0,int i1,int j0,int j1) {
    const int axis=side/2, sign=(side&1) ? 1 : -1;
    const std::size_t area=std::size_t(n)*n, cells=area*n, stride[3]={area,std::size_t(n),1};
    const std::size_t offset=(side&1) ? (n-1)*stride[axis] : 0;
    for (int s=first; s<end; ++s) {
        const auto* src=field(in,s,axis,modes*cells);
        for (const auto& column: columns[axis]) {
            for (int i=i0; i<i1; ++i) for (int j=j0; j<j1; ++j) {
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

struct route {
    face here;
    position neighbor;
    int peer, delta, quadrant;
    std::size_t scalar_panel, hydro_panel;
};
struct patch {
    int i0,i1,j0,j1;
    int area() const { return (i1-i0)*(j1-j0); }
};
patch source_patch(int n,int delta,int q) {
    if (delta<=0) return {0,n,0,n};
    const int i=q/2*n,j=q%2*n;
    return {i/2,(i+n+1)/2,j/2,(j+n+1)/2};
}
void gather(const octree_rhs_input& in,int side,int first,int end,int n,patch p,double* out) {
    if (end-first!=10) {
        pack(in,side,first,end,n,out,p.i0,p.i1,p.j0,p.j1);
        return;
    }
    const int axis=side/2, area=n*n, stride[3]={area,n,1};
    const int edge=(side&1) ? (n-1)*stride[axis] : 0;
    for (int m=0;m<fields*modes;++m)
        for (int i=p.i0;i<p.i1;++i) for (int j=p.j0;j<p.j1;++j)
            *out++=in.gas[std::size_t(m)*area*n+edge+i*stride[(axis+1)%3]+j*stride[(axis+2)%3]];
}

struct peer {
    int rank;
    std::size_t begin,end;
    std::size_t send_offset,recv_offset;
};
}

struct pan_exchange::implementation {
    MPI_Comm comm=MPI_COMM_NULL;
    int rank, depth,n;
    position first;
    std::vector<int> levels, span;
    std::vector<extent> owners;
    std::vector<route> copies,imports,exports;
    std::vector<peer> peers;
    std::vector<MPI_Request> requests;
    std::size_t scalar_panels=0,hydro_panels=0,slot;
    std::unique_ptr<double[]> hydro,scalar,send,recv,scratch;

    std::pair<position,int> locate(const std::array<int,3>& xyz) const {
        position pos=0;
        int d=0;
        while (span[pos]>1) {
            const int bit=depth-1-d++;
            if (bit<0) throw std::invalid_argument("Pan octree exceeds maximum level");
            int child=0;
            for (int a=0;a<3;++a) child|=((xyz[a]>>bit)&1)<<a;
            ++pos;
            for (int k=0;k<child;++k) pos+=span[pos];
        }
        return {pos,d};
    }
    int owner(position pos) const {
        return std::lower_bound(owners.begin(),owners.end(),pos,
            [](const extent& e,position p){return e.end<=p;})->rank;
    }

    implementation(MPI_Comm communicator,const std::vector<multigrid::mesh_block>& blocks,
            const std::vector<std::array<int,3>>& xyz,int max_level,int width,
            const std::vector<int>& input_levels):depth(max_level),n(width),levels(input_levels),
            slot(std::size_t(n)*n*face_modes) {
        int size;
        MPI_Comm_rank(communicator,&rank);
        MPI_Comm_size(communicator,&size);
        if (depth<0 || depth>20 || n<1 || slot>std::size_t(std::numeric_limits<int>::max())/10)
            throw std::invalid_argument("invalid Pan octree geometry");
        first=blocks.empty()?0:blocks.front().position;
        std::array<position,2> bounds{first,first+position(blocks.size())};
        std::vector<std::array<position,2>> ranges(size);
        MPI_Allgather(bounds.data(),2,MPI_INT64_T,ranges.data(),2,MPI_INT64_T,communicator);
        std::vector<int> sizes(size),offsets(size);
        int bytes=0;
        for (int r=0;r<size;++r) {
            const auto len=ranges[r][1]-ranges[r][0];
            if (len) owners.push_back({ranges[r][0],ranges[r][1],r});
            sizes[r]=(len+7)/8;
            offsets[r]=bytes;
            bytes+=sizes[r];
        }
        std::sort(owners.begin(),owners.end(),[](auto a,auto b){return a.first<b.first;});
        position count=0;
        for (auto e:owners) {
            if (e.first!=count) throw std::invalid_argument("noncontiguous Pan octree partition");
            count=e.end;
        }
        if (count<=0 || count>std::numeric_limits<int>::max())
            throw std::length_error("invalid Pan octree size");
        // One bit per tree node, shared once by all halo and multigrid plans.
        std::vector<unsigned char> flags(bytes);
        for (std::size_t i=0;i<blocks.size();++i)
            flags[offsets[rank]+i/8]|=int(blocks[i].refined)<<(i%8);
        MPI_Allgatherv(MPI_IN_PLACE,0,MPI_BYTE,flags.data(),sizes.data(),offsets.data(),MPI_BYTE,communicator);
        span.resize(count);
        for (auto it=owners.rbegin();it!=owners.rend();++it) for (position pos=it->end;pos-->it->first;) {
            auto i=pos-it->first;
            position next=pos+1;
            if ((flags[offsets[it->rank]+i/8]>>(i%8))&1)
                for (int child=0;child<8;++child) {
                    if (next>=count) throw std::invalid_argument("incomplete Pan octree");
                    next+=span[next];
                }
            span[pos]=int(next-pos);
        }
        if (span[0]!=count) throw std::invalid_argument("invalid Pan octree root");
        if (levels.empty()) {
            levels.resize(blocks.size());
            auto walk=[&](auto& self,position pos,int d)->void {
                if (pos>=first && pos-first<position(blocks.size())) levels[pos-first]=d;
                if (span[pos]>1) {
                    position child=pos+1;
                    for (int k=0;k<8;++k) {self(self,child,d+1);child+=span[child];}
                }
            };
            walk(walk,0,0);
        }
        int invalid=xyz.size()!=blocks.size() || levels.size()!=blocks.size();
        for (std::size_t i=0;i<blocks.size() && !invalid;++i) {
            invalid|=blocks[i].position!=first+position(i);
            if (blocks[i].refined) continue;
            const int d=levels[i];
            if (d<0 || d>depth) {invalid=1;break;}
            const int width=1<<(depth-d),extent=1<<depth;
            auto base=xyz[i];
            for (auto& x:base) {
                if (x<0 || x>=(1<<d)) invalid=1;
                else x*=width;
            }
            if (invalid || locate(base)!=std::make_pair(first+position(i),d)) {invalid=1;break;}
            for (int side=0;side<6;++side) {
                const int axis=side/2,t=(axis+1)%3,b=(axis+2)%3;
                auto other=base;
                other[axis]+=(side&1)?width:-1;
                if (other[axis]<0 || other[axis]>=extent) continue;
                const int delta=locate(other).second-d;
                if (std::abs(delta)>1) {invalid=1;break;}
                const int pieces=delta>0?4:1;
                const auto scalar_panel=scalar_panels++, hydro_panel=hydro_panels;
                hydro_panels+=pieces;
                for (int k=0;k<pieces;++k) {
                    other[t]=base[t]+(k/2)*(width/2);
                    other[b]=base[b]+(k%2)*(width/2);
                    const auto [pos,ld]=locate(other);
                    if (ld!=d+delta) {invalid=1;break;}
                    const int q=delta<0 ? 2*(xyz[i][t]&1)+(xyz[i][b]&1) : k;
                    route link{{i,side},pos,owner(pos),delta,q,scalar_panel,hydro_panel};
                    if (link.peer==rank) copies.push_back(link);
                    else imports.push_back(link);
                }
            }
        }
        MPI_Allreduce(MPI_IN_PLACE,&invalid,1,MPI_INT,MPI_MAX,communicator);
        if (invalid) throw std::invalid_argument("Pan requires a face-balanced octree and native leaf coordinates");
        exports=imports;
        std::sort(imports.begin(),imports.end(),[](auto a,auto b){
            return std::tie(a.peer,a.here.node,a.here.side,a.quadrant)<std::tie(b.peer,b.here.node,b.here.side,b.quadrant);
        });
        std::sort(exports.begin(),exports.end(),[](auto a,auto b){
            return std::make_tuple(a.peer,a.neighbor,a.here.side^1,a.quadrant)<std::make_tuple(b.peer,b.neighbor,b.here.side^1,b.quadrant);
        });
        std::size_t sw=0,rw=0;
        for (std::size_t i=0;i<imports.size();) {
            const auto begin=i,so=sw,ro=rw;
            const int r=imports[i].peer;
            while (i<imports.size() && imports[i].peer==r) {
                sw+=source_patch(n,exports[i].delta,exports[i].quadrant).area()*face_modes;
                rw+=source_patch(n,-imports[i].delta,imports[i].quadrant).area()*face_modes;
                ++i;
            }
            if (std::max(sw-so,rw-ro)>std::size_t(std::numeric_limits<int>::max())/trace_fields) invalid=1;
            peers.push_back({r,begin,i,so,ro});
        }
        MPI_Allreduce(MPI_IN_PLACE,&invalid,1,MPI_INT,MPI_MAX,communicator);
        if (invalid) throw std::length_error("Pan MPI packet exceeds count range");
        MPI_Comm_dup(communicator,&comm);
        if (sw) send=allocate_field(sw*trace_fields);
        if (rw) recv=allocate_field(rw*trace_fields);
        if (std::any_of(copies.begin(),copies.end(),[](auto e){return e.delta!=0;}))
            scratch=allocate_field(trace_fields*slot);
        requests.resize(2*peers.size());
    }
    ~implementation() {if (comm!=MPI_COMM_NULL) MPI_Comm_free(&comm);}

    void fill(std::vector<octree_rhs_input>& local,int begin,int end) {
        const bool ldg=(begin==6 || begin==7) && end==begin+1;
        const bool oe=begin==0 && end==10;
        if (local.size()!=levels.size() || !((begin==0 && end==8) || (begin==8 && end==10) || ldg || oe))
            throw std::invalid_argument("invalid Pan halo exchange");
        if (ldg && !scalar) scalar=allocate_field(2*slot*scalar_panels);
        if (!ldg && !hydro) hydro=allocate_field(trace_fields*slot*hydro_panels);
        if (begin==0 || begin==6) for (auto& in:local) std::fill_n(in.ghost,6,nullptr);
        const int slots=end-begin;
        auto target=[&](const route& e) {
            auto* base=ldg ? scalar.get()+e.scalar_panel*2*slot : hydro.get()+e.hydro_panel*trace_fields*slot;
            auto& in=local[e.here.node];
            in.ghost[e.here.side]=base;
            in.finer[e.here.side]=e.delta>0;
            if (ldg) return base+(begin-6)*slot;
            return base+((e.delta>0 ? e.quadrant*trace_fields : 0)+begin)*slot;
        };
        // Each coarse LDG trace receives four mass-adjoint contributions.
        if (ldg) {
            auto clear=[&](const auto& links) {
                for (const auto& e:links) if (e.delta>0 && e.quadrant==0 && (begin!=7 || (e.here.side&1)))
                    std::fill_n(target(e),slot,0.0);
            };
            clear(copies);clear(imports);
        }
        auto consume=[&](const route& e,const double* src) {
            double* dst=target(e);
            const int area=n*n;
            if (!e.delta || (e.delta>0 && !ldg)) {
                std::copy_n(src,slots*slot,dst);
                return;
            }
            const int q=e.quadrant, axis=e.here.side/2;
            const patch p=source_patch(n,-e.delta,q);
            for (int i=0;i<n;++i) for (int j=0;j<n;++j) {
                const int x=q/2*n+i,y=q%2*n+j;
                const int coarse=x/2*n+y/2, fine=i*n+j;
                const int off=(x/2-p.i0)*(p.j1-p.j0)+(y/2-p.j0);
                if (oe) {
                    int half[3];
                    half[axis]=(e.here.side&1)^1;
                    half[(axis+1)%3]=x%2; half[(axis+2)%3]=y%2;
                    for (int f=0;f<fields;++f) subdivide_volume(src+f*modes*p.area()+off,p.area(),half,
                        dst+f*modes*area+fine,area);
                    continue;
                }
                for (int b=0;b<4;++b) for (int c=0;b+c<4;++c) {
                    const int child=face_mode(b,c);
                    for (int u=b;u<4;++u) for (int v=c;u+v<4;++v) {
                        const double coeff=half_legendre(u,b,2*(x%2)-1)*half_legendre(v,c,2*(y%2)-1);
                        if (coeff==0) continue;
                        const int parent=face_mode(u,v);
                        if (e.delta<0) {
                            for (int k=0;k<slots;++k) {
                                auto& h=dst[(k*face_modes+child)*area+fine];
                                const double value=coeff*src[(k*face_modes+parent)*p.area()+off];
                                if (u==b && v==c) h=value; else h+=value;
                            }
                        } else {
                            const double weight=0.25*(2*u+1)*(2*v+1)/((2*b+1)*(2*c+1));
                            dst[parent*area+coarse]+=weight*coeff*src[child*area+fine];
                        }
                    }
                }
            }
        };
        for (std::size_t k=0;k<peers.size();++k) {
            const auto& peer=peers[k];
            auto* packet=send.get()+slots*peer.send_offset;
            auto* cursor=packet;
            std::size_t incoming=0;
            for (auto i=peer.begin;i<peer.end;++i) {
                const auto& r=imports[i];
                if (begin!=7 || (r.here.side&1))
                    incoming+=slots*face_modes*source_patch(n,-r.delta,r.quadrant).area();
                const auto& e=exports[i];
                if (begin==7 && (e.here.side&1)) continue;
                const auto p=source_patch(n,e.delta,e.quadrant);
                gather(local[e.here.node],e.here.side,begin,end,n,p,cursor);
                cursor+=slots*face_modes*p.area();
            }
            requests[2*k]=requests[2*k+1]=MPI_REQUEST_NULL;
            if (incoming) MPI_Irecv(recv.get()+slots*peer.recv_offset,int(incoming),MPI_DOUBLE,
                peer.rank,0,comm,&requests[2*k]);
            if (cursor!=packet) MPI_Isend(packet,int(cursor-packet),MPI_DOUBLE,peer.rank,0,comm,&requests[2*k+1]);
        }
        for (const auto& e:copies) {
            if (begin==7 && !(e.here.side&1)) continue;
            auto p=source_patch(n,-e.delta,e.quadrant);
            const bool direct=e.delta==0 || (e.delta>0 && !ldg);
            auto* dest=direct ? target(e) : scratch.get();
            gather(local[e.neighbor-first],e.here.side^1,begin,end,n,p,dest);
            if (!direct) consume(e,dest);
        }
        if (!requests.empty()) MPI_Waitall(int(requests.size()),requests.data(),MPI_STATUSES_IGNORE);
        for (const auto& peer:peers) {
            const auto* cursor=recv.get()+slots*peer.recv_offset;
            for (auto i=peer.begin;i<peer.end;++i) {
                const auto& e=imports[i];
                if (begin==7 && !(e.here.side&1)) continue;
                consume(e,cursor);
                cursor+=slots*face_modes*source_patch(n,-e.delta,e.quadrant).area();
            }
        }
    }
};
pan_exchange::pan_exchange(MPI_Comm comm,const std::vector<multigrid::mesh_block>& blocks,
        const std::vector<std::array<int,3>>& locations,int level,int n,const std::vector<int>& levels)
  : impl_(std::make_unique<implementation>(comm,blocks,locations,level,n,levels)) {}
pan_exchange::~pan_exchange()=default;
int pan_exchange::level(std::size_t b) const {return impl_->levels.at(b);}
std::pair<int,int> pan_exchange::owner_level_at(const std::array<int,3>& xyz) const {
    for (int x:xyz) if (x<0 || x>=(1<<impl_->depth)) throw std::out_of_range("outside Pan octree");
    const auto [pos,d]=impl_->locate(xyz);
    return {impl_->owner(pos),d};
}
void pan_exchange::fill(std::vector<octree_rhs_input>& local,int first,int end) {impl_->fill(local,first,end);}
void pan_exchange::fill_oe(std::vector<octree_rhs_input>& local) {impl_->fill(local,0,10);}
}

// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/gravity/pan_exchange.hpp"
#include "octotiger/unitiger/pan_dg.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <tuple>
#include "octotiger/unitiger/pan_subcell_flux.hpp"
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
        case 5: return in.dual_energy ? in.gas+fields*span : (in.eq_energy ? in.eq_energy : in.p_eq);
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
    struct fv_source { face src; int cell,compact; };
    struct fv_destination {
        std::size_t panel;
        int count=0,index[4],half[4];
    };
    std::vector<fv_source> fv_send,fv_local;
    std::vector<fv_destination> fv_recv,fv_copy;
    std::vector<int> fv_map,fv_base,fv_size;
    std::vector<std::size_t> fv_sends,fv_recvs;
    std::unique_ptr<double[]> fv_halos,fv_sendbuf,fv_recvbuf;
    int fv_components=0, mean_rows=0;
    bool fv_tau=false;
    std::size_t scalar_panels=0,hydro_panels=0,slot;
    std::unique_ptr<double[]> hydro,scalar,means,send,recv,scratch;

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

    // Compact constant fields (limiter means and fine-volume face flags)
    // share the topology and peer message order with the modal exchange.
    template<class Value=double,class Gather,class Consume>
    void exchange_patches(int rows,Gather gather_face,Consume consume_face) {
        const auto type=std::is_same_v<Value,double> ? MPI_DOUBLE : MPI_UNSIGNED_CHAR;
        const auto per_face=std::size_t(rows)*n*n;
        // send and recv offsets are measured in single modal slots (10 rows).
        for (std::size_t k=0;k<peers.size();++k) {
            const auto& peer=peers[k];
            auto* packet=reinterpret_cast<Value*>(send.get())+peer.send_offset/face_modes*rows;
            auto* cursor=packet;
            std::size_t incoming=0;
            for (auto i=peer.begin;i<peer.end;++i) {
                const auto& e=exports[i];const auto& r=imports[i];
                const auto p=source_patch(n,e.delta,e.quadrant);
                gather_face(e.here,p,cursor);
                cursor+=rows*p.area();
                incoming+=rows*source_patch(n,-r.delta,r.quadrant).area();
            }
            MPI_Irecv(reinterpret_cast<Value*>(recv.get())+peer.recv_offset/face_modes*rows,int(incoming),type,
                peer.rank,0,comm,&requests[2*k]);
            MPI_Isend(packet,int(cursor-packet),type,peer.rank,0,comm,&requests[2*k+1]);
        }
        if (!copies.empty() && !scratch) scratch=allocate_field(std::max(per_face,trace_fields*slot));
        for (const auto& e:copies) {
            const auto p=source_patch(n,-e.delta,e.quadrant);
            gather_face({std::size_t(e.neighbor-first),e.here.side^1},p,reinterpret_cast<Value*>(scratch.get()));
            consume_face(e,p,reinterpret_cast<Value*>(scratch.get()));
        }
        if (!requests.empty()) MPI_Waitall(int(requests.size()),requests.data(),MPI_STATUSES_IGNORE);
        for (const auto& peer:peers) {
            const auto* cursor=reinterpret_cast<Value*>(recv.get())+peer.recv_offset/face_modes*rows;
            for (auto i=peer.begin;i<peer.end;++i) {
                const auto& e=imports[i];const auto p=source_patch(n,-e.delta,e.quadrant);
                consume_face(e,p,cursor);
                cursor+=rows*p.area();
            }
        }
    }
    void fill_means(std::vector<octree_rhs_input>& local,bool energy_max=false) {
        const int area=n*n;
        const int rows=energy_max ? 1 : fields;
        // Reuse the large modal face buffer whenever it already exists.
        auto* buffer=hydro.get();
        if (!buffer) {
            if (rows>mean_rows) {
                means=allocate_field(rows*area*scalar_panels);
                mean_rows=rows;
            }
            buffer=means.get();
        }
        for (auto& in:local) std::fill_n(in.ghost,6,nullptr);
        auto clear=[&](const auto& links) {
            for (const auto& e:links) if (e.delta>0 && e.quadrant==0)
                std::fill_n(buffer+e.scalar_panel*rows*area,rows*area,
                    energy_max ? -std::numeric_limits<double>::infinity() : 0.0);
        };
        clear(copies);clear(imports);
        auto gather_mean=[&](face f,patch p,double* out) {
            const int a=f.side/2,stride[]={area,n,1},edge=(f.side&1)?(n-1)*stride[a]:0;
            for (int k=0;k<rows;++k) for (int i=p.i0;i<p.i1;++i) for (int j=p.j0;j<p.j1;++j)
                *out++=(energy_max ? local[f.node].energy : local[f.node].gas+k*area*n)
                    [edge+i*stride[(a+1)%3]+j*stride[(a+2)%3]];
        };
        auto receive=[&](const route& e,patch p,const double* src) {
            auto* dst=buffer+e.scalar_panel*rows*area;
            auto& in=local[e.here.node];in.ghost[e.here.side]=dst;
            in.finer[e.here.side]=e.delta>0;in.coarser[e.here.side]=e.delta<0;
            if (!e.delta) {std::copy_n(src,rows*area,dst);return;}
            for (int k=0;k<rows;++k) for (int i=0;i<n;++i) for (int j=0;j<n;++j) {
                const int x=e.quadrant/2*n+i,y=e.quadrant%2*n+j;
                if (e.delta>0) {
                    auto& dest=dst[k*area+x/2*n+y/2];
                    const double value=src[k*area+i*n+j];
                    dest=energy_max ? std::max(dest,value) : dest+0.25*value;
                }
                else dst[k*area+i*n+j]=src[k*p.area()+(x/2-p.i0)*(p.j1-p.j0)+y/2-p.j0];
            }
        };
        exchange_patches(rows,gather_mean,receive);
    }

    int face_cell(int side,int i,int j) const {
        const int axis=side/2,stride[]={n*n,n,1};
        return ((side&1)?(n-1)*stride[axis]:0)+i*stride[(axis+1)%3]+j*stride[(axis+2)%3];
    }

    void prepare_fv(std::vector<octree_rhs_input>& local,bool omit_reference,bool dual_energy) {
        fv_tau=dual_energy;
        fv_components=fields+int(dual_energy || !omit_reference);
        const int packet=fv_components*subcell_face;
        const int area=n*n;
        fv_send.clear();fv_local.clear();fv_recv.clear();fv_copy.clear();
        fv_map.assign(hydro_panels*area,-1);
        fv_size.assign(hydro_panels,0);
        fv_base.resize(hydro_panels);
        fv_sends.assign(peers.size()+1,0);
        fv_recvs.assign(peers.size()+1,0);
        for (std::size_t k=0;k<peers.size();++k) {
            for (auto j=peers[k].begin;j<peers[k].end;++j) {
                const auto& e=exports[j];const auto p=source_patch(n,e.delta,e.quadrant);
                const auto* index=local[e.here.node].fv.index;
                if (!index) continue;
                for (int i=p.i0;i<p.i1;++i) for (int y=p.j0;y<p.j1;++y) {
                    const int c=face_cell(e.here.side,i,y);
                    if (index[c]>=0) fv_send.push_back({e.here,c,index[c]});
                }
            }
            fv_sends[k+1]=fv_send.size();
        }
        auto gather_flags=[&](face f,patch p,unsigned char* out) {
            const auto* index=local[f.node].fv.index;
            for (int i=p.i0;i<p.i1;++i) for (int j=p.j0;j<p.j1;++j)
                *out++=index && index[face_cell(f.side,i,j)]>=0;
        };
        auto consume_flags=[&](const route& e,patch p,const unsigned char* flags) {
            const auto panel=e.hydro_panel;
            auto* index=fv_map.data()+(panel+(e.delta>0 ? e.quadrant : 0))*area;
            for (int i=p.i0;i<p.i1;++i) for (int j=p.j0;j<p.j1;++j) {
                if (!*flags++) continue;
                fv_destination dest{panel};
                if (e.delta<0) {
                    for (int t=0;t<4;++t) {
                        const int x=2*i+t/2-(e.quadrant/2)*n,y=2*j+t%2-(e.quadrant%2)*n;
                        if (x<0 || x>=n || y<0 || y>=n) continue;
                        dest.half[dest.count]=t;
                        index[x*n+y]=dest.index[dest.count++]=fv_size[panel]++;
                    }
                } else {
                    dest.count=1;dest.half[0]=-1;
                    index[i*n+j]=dest.index[0]=fv_size[panel]++;
                }
                if (e.peer==rank) {
                    const face source{std::size_t(e.neighbor-first),e.here.side^1};
                    const int c=face_cell(source.side,i,j);
                    fv_local.push_back({source,c,local[source.node].fv.index[c]});
                    fv_copy.push_back(dest);
                } else {
                    fv_recv.push_back(dest);
                    const auto k=std::lower_bound(peers.begin(),peers.end(),e.peer,
                        [](const peer& p,int r){return p.rank<r;})-peers.begin();
                    ++fv_recvs[1+k];
                }
            }
        };
        exchange_patches<unsigned char>(1,gather_flags,consume_flags);
        std::size_t total=0;
        int invalid=0;
        for (std::size_t i=0;i<hydro_panels;++i) {
            if (total>std::size_t(std::numeric_limits<int>::max())-fv_size[i]) invalid=1;
            fv_base[i]=invalid?0:int(total);
            total+=fv_size[i];
        }
        for (std::size_t k=1;k<fv_recvs.size();++k) {
            const auto max_count=std::size_t(std::numeric_limits<int>::max())/packet;
            invalid|=fv_recvs[k]>max_count || fv_sends[k]-fv_sends[k-1]>max_count;
            fv_recvs[k]+=fv_recvs[k-1];
        }
        MPI_Allreduce(MPI_IN_PLACE,&invalid,1,MPI_INT,MPI_MAX,comm);
        if (invalid) throw std::length_error("Pan FV MPI packet exceeds count range");
        fv_halos=total ? allocate_field(total*packet) : nullptr;
        fv_sendbuf=fv_send.empty()?nullptr:allocate_field(fv_send.size()*packet);
        fv_recvbuf=fv_recv.empty()?nullptr:allocate_field(fv_recv.size()*packet);
        for (auto& node:local) {
            std::fill_n(node.fv_index,6,nullptr);std::fill_n(node.fv_face,6,nullptr);
            std::fill_n(node.fv_faces,6,0);
        }
        auto bind=[&](const auto& routes) {
            for (const auto& e:routes) if (fv_size[e.hydro_panel]) {
                auto& node=local[e.here.node];
                node.fv_index[e.here.side]=fv_map.data()+e.hydro_panel*area;
                node.fv_face[e.here.side]=fv_halos.get()+std::size_t(fv_base[e.hydro_panel])*packet;
                node.fv_faces[e.here.side]=fv_size[e.hydro_panel];
            }
        };
        bind(copies);bind(imports);
    }

    void fill_fv(const std::vector<octree_rhs_input>& in) {
        const int packet=fv_components*subcell_face;
        auto pack_fv=[&](const fv_source& f,double* data) {
            const auto& v=in[f.src.node];const int axis=f.src.side/2;
            for (int bin=0;bin<49;++bin) {
                const int sub=subcell_face_id(axis,f.src.side&1,bin/7,bin%7,-1);
                const auto* conserved=v.fv.conserved+f.compact*(fields+int(fv_tau))*subcells_per_cell;
                for (int k=0;k<4;++k) data[k*49+bin]=conserved[k*subcells_per_cell+sub];
                data[4*49+bin]=v.fv.gas_energy ?
                    v.fv.gas_energy[f.compact*subcells_per_cell+sub] : conserved[4*subcells_per_cell+sub];
                if (fv_tau) data[5*49+bin]=conserved[5*subcells_per_cell+sub];
                else if (fv_components>fields) data[5*49+bin]=v.euler_only?0:subcell_reference(v,f.cell,sub);
            }
        };
        auto unpack_fv=[&](const fv_destination& dest,const double* data) {
            for (int k=0;k<dest.count;++k) {
                auto* out=fv_halos.get()+std::size_t(fv_base[dest.panel]+dest.index[k])*packet;
                const int half=dest.half[k];
                if (half<0) std::copy_n(data,packet,out);
                else for (int f=0;f<fv_components;++f) for (int i=0;i<7;++i) for (int j=0;j<7;++j)
                    *out++=data[f*49+((7*(half/2)+i)/2)*7+(7*(half%2)+j)/2];
            }
        };
        for (std::size_t k=0;k<peers.size();++k) {
            auto count=fv_recvs[k+1]-fv_recvs[k];
            requests[2*k]=requests[2*k+1]=MPI_REQUEST_NULL;
            if (count) MPI_Irecv(fv_recvbuf.get()+fv_recvs[k]*packet,int(count*packet),MPI_DOUBLE,
                peers[k].rank,1,comm,&requests[2*k]);
            for (auto i=fv_sends[k];i<fv_sends[k+1];++i) pack_fv(fv_send[i],fv_sendbuf.get()+i*packet);
            count=fv_sends[k+1]-fv_sends[k];
            if (count) MPI_Isend(fv_sendbuf.get()+fv_sends[k]*packet,int(count*packet),MPI_DOUBLE,
                peers[k].rank,1,comm,&requests[2*k+1]);
        }
        double tmp[6*49];
        for (std::size_t i=0;i<fv_local.size();++i) {pack_fv(fv_local[i],tmp);unpack_fv(fv_copy[i],tmp);}
        if (!requests.empty()) MPI_Waitall(int(requests.size()),requests.data(),MPI_STATUSES_IGNORE);
        for (std::size_t i=0;i<fv_recv.size();++i) unpack_fv(fv_recv[i],fv_recvbuf.get()+i*packet);
    }

    void fill(std::vector<octree_rhs_input>& local,int begin,int end,bool omit_reference=false) {
        const bool ldg=(begin==6 || begin==7) && end==begin+1;
        const bool oe=begin==0 && end==10;
        if ((omit_reference && (begin!=0 || end!=8)) || local.size()!=levels.size() || !((begin==0 && end==8) || (begin==8 && end==10) || ldg || oe))
            throw std::invalid_argument("invalid Pan halo exchange");
        if (ldg && !scalar) scalar=allocate_field(2*slot*scalar_panels);
        if (!ldg && !hydro) hydro=allocate_field(trace_fields*slot*hydro_panels);
        if (begin==0 || begin==6) for (auto& in:local) std::fill_n(in.ghost,6,nullptr);
        const int slots=end-begin-int(omit_reference);
        auto pack_route=[&](const octree_rhs_input& in,int side,patch p,double* out,bool in_place) {
            if (!omit_reference) return gather(in,side,begin,end,n,p,out);
            gather(in,side,0,5,n,p,out);
            gather(in,side,6,8,n,p,out+(in_place ? 6 : 5)*face_modes*p.area());
        };
        auto target=[&](const route& e) {
            auto* base=ldg ? scalar.get()+e.scalar_panel*2*slot : hydro.get()+e.hydro_panel*trace_fields*slot;
            auto& in=local[e.here.node];
            in.ghost[e.here.side]=base;
            in.finer[e.here.side]=e.delta>0;
            in.coarser[e.here.side]=e.delta<0;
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
                if (omit_reference) {
                    std::copy_n(src,5*slot,dst);
                    std::copy_n(src+5*slot,2*slot,dst+6*slot);
                } else std::copy_n(src,slots*slot,dst);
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
                                auto& h=dst[((k+int(omit_reference && k>=5))*face_modes+child)*area+fine];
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
                pack_route(local[e.here.node],e.here.side,p,cursor,false);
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
            pack_route(local[e.neighbor-first],e.here.side^1,p,dest,direct);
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
        if (fv_components && begin==0 && end==8) fill_fv(local);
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
void pan_exchange::fill(std::vector<octree_rhs_input>& local,int first,int end,bool omit_reference) {
    impl_->fill(local,first,end,omit_reference);
}
void pan_exchange::fill_means(std::vector<octree_rhs_input>& local) {impl_->fill_means(local);}
void pan_exchange::fill_energy_max(std::vector<octree_rhs_input>& local) {impl_->fill_means(local,true);}
void pan_exchange::prepare_fv(std::vector<octree_rhs_input>& local,bool omit_reference,bool dual_energy) {
    impl_->prepare_fv(local,omit_reference,dual_energy);
}
void pan_exchange::fill_oe(std::vector<octree_rhs_input>& local) {impl_->fill(local,0,10);}
}

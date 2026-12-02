// Distributed under the Boost Software License, Version 1.0.
#include <hpx/config/compiler_specific.hpp>
#if !defined(HPX_COMPUTE_DEVICE_CODE)
#include "octotiger/weno_amr_exchange.hpp"
#include "octotiger/node_registry.hpp"
#include "octotiger/problem.hpp"
#include "octotiger/test_problems/amr/amr.hpp"
#include "octotiger/test_problems/amr/mms.hpp"
#include "octotiger/unitiger/weno_halo.hpp"
#include "octotiger/unitiger/weno_wall.hpp"
#include "octotiger/unitiger/weno_prolongation.hpp"
#include "octotiger/unitiger/weno_transfer_plan.hpp"

#include <hpx/include/actions.hpp>
#include <hpx/include/async.hpp>
#include <hpx/include/performance_counters.hpp>
#include <hpx/serialization/serialize_buffer.hpp>
#include <atomic>
#include <cstdio>
#include <map>
#include <set>
#include <unordered_map>

namespace weno_amr {
namespace {
using id = node_location::node_id;
using scheme = unitiger_reconstruction::scheme;
using packet = hpx::serialization::serialize_buffer<double>;
using mesh = std::vector<std::vector<id>>;
struct source {
    int rank;
    id block;
    int cell;
    bool restricted;
};
struct write_item {
    id block;
    int cell, child, slot;
    bool restricted;
    unsigned char walls=0;
    template<class Archive> void serialize(Archive& ar,unsigned) { ar & block & cell & child & slot & restricted & walls; }
};
struct address { int rank, slot; };
struct ghost { int cell; address value; };
struct parent_interpolation {
    std::array<double,3> position;
    std::vector<address> data;
    std::array<int,8> outputs;
};
struct level_plan {
    std::vector<int> sizes;
    int receive_peers=0, computed_cells=0;
    std::map<id,std::vector<ghost>> receivers;
    std::vector<parent_interpolation> parents;
};
struct receive_stage {
    explicit receive_stage(const level_plan& p) : packets(p.sizes.size()), remaining(p.receive_peers),
            readers(p.receivers.size()), ready(done.get_future().share()) {}
    std::vector<packet> packets;
    packet computed;
    int remaining,readers;
    hpx::promise<void> done;
    hpx::shared_future<void> ready;
};
struct send_stage { packet payload; int arrivals=0; };
struct send_route {
    int destination, level, size, blocks, raw;
    std::map<std::size_t,send_stage> epochs;
};
struct block_job { int route; std::vector<write_item> values; };
struct routes {
    std::vector<send_route> lists;
    std::map<std::pair<id,int>,std::vector<block_job>> by_block;
};
routes outgoing;
std::map<int,level_plan> incoming;
std::map<std::pair<int,std::size_t>,std::shared_ptr<receive_stage>> received;
hpx::spinlock lock;
std::size_t generation=0;
std::atomic<std::uint64_t> parcels_sent{0}, raw_bytes{0}, child_bytes{0}, energy_bytes{0}, energy_parcels{0};
std::vector<id> resident_blocks;
using face_map = std::unordered_map<id,unsigned char>;
face_map known_trace_faces;
scheme method;
std::vector<point> offsets;
std::array<int,125> stencil_index;
int ghost_width=0, pitch=0;

// Negative keys denote the independently scheduled final-stage scalar halo.
int energy_key(int level) { return -1-level; }
int fields(int key) { return key<0 ? 1 : opts().n_fields; }
packet fresh(int slots,int nf) {
    packet p(std::size_t(slots)*nf);
#ifndef NDEBUG
    std::fill_n(p.data(),p.size(),std::numeric_limits<double>::signaling_NaN());
#endif
    return p;
}

std::unique_ptr<double[]> family_buffer(int nf) {
    std::unique_ptr<double[]> result(new double[8*nf]);
#ifndef NDEBUG
    std::fill_n(result.get(),8*nf,std::numeric_limits<double>::signaling_NaN());
#endif
    return result;
}

std::shared_ptr<receive_stage> stage_for(int level,std::size_t cycle) {
    auto& p=received[{level,cycle}];
    if (!p) p=std::make_shared<receive_stage>(incoming.at(level));
    return p;
}

const double* values(const receive_stage& stage,address a,int nf) {
    const packet& p = a.rank<0 ? stage.computed : stage.packets[a.rank];
    return p.data()+nf*a.slot;
}

struct stencil_field {
    const std::array<const double*,33>& data;
    int f;
    double operator[](int i) const {
        assert(i>=0 && i<125 && stencil_index[i]>=0);
        return data[stencil_index[i]][f];
    }
};
struct stencil_state {
    std::array<const double*,33> data;
    int nf;
    int size() const { return nf; }
    stencil_field operator[](int f) const { return {data,f}; }
};

void finish(int level,const level_plan& plan,receive_stage& stage) {
    if (plan.parents.empty()) return;
    grid::configure_hydro_physics();
    const int nf=opts().n_fields;
    stage.computed=fresh(plan.computed_cells,nf);
    auto family=family_buffer(nf);
    const double h=std::ldexp(2.0*grid::get_scaling_factor()/INX,1-level);
    stencil_state state;
    state.nf=nf;
    for (const auto& p : plan.parents) {
        for (std::size_t i=0; i<p.data.size(); ++i) state.data[i]=values(stage,p.data[i],nf);
        unitiger_reconstruction::prolong_family(method,state,62,{25,5,1},h,p.position,family.get());
        for (int c=0; c<8; ++c) if (p.outputs[c]>=0) {
            auto* dest=stage.computed.data()+nf*p.outputs[c];
            for (int f=0; f<nf; ++f) dest[f]=family[8*f+c];
        }
    }
}

void receive(std::size_t gen,int from,int level,std::size_t cycle,packet payload) {
    const auto& plan=incoming.at(level);
    if (gen!=generation || payload.size()!=std::size_t(plan.sizes.at(from))*fields(level))
        throw std::logic_error("Stale or invalid coarse/fine halo packet");
    std::shared_ptr<receive_stage> stage;
    {
        std::lock_guard<hpx::spinlock> guard(lock);
        stage=stage_for(level,cycle);
        if (stage->packets[from].size()) throw std::logic_error("Duplicate coarse/fine halo packet");
        stage->packets[from]=std::move(payload);
        if (--stage->remaining) return;
    }
    try {
        finish(level,plan,*stage);
        stage->done.set_value();
    } catch (...) {
        stage->done.set_exception(std::current_exception());
    }
}

void install_send(int dest,int level,int count,std::vector<write_item> items) {
    std::map<std::pair<id,int>,std::vector<write_item>> blocks;
    int raw = 0;
    for (auto item : items) {
        blocks[{item.block,level<0 ? 2 : int(item.restricted)}].push_back(item);
        raw += item.child<0;
    }
    std::lock_guard<hpx::spinlock> guard(lock);
    const int index=outgoing.lists.size();
    outgoing.lists.push_back({dest,level,count,int(blocks.size()),raw,{}});
    for (auto& pair : blocks) {
        auto& v=pair.second;
        std::sort(v.begin(),v.end(),[](auto a,auto b){return a.cell<b.cell;});
        outgoing.by_block[pair.first].push_back({index,std::move(v)});
    }
}

std::vector<id> reset_mesh(std::size_t gen) {
    generation=gen;
    ghost_width=grid::configured_ghost_width();
    pitch=INX+2*ghost_width;
    outgoing={}; incoming.clear(); received.clear();
    method=unitiger_reconstruction::parse_scheme(opts().hydro_reconstruction);
    offsets=stencil(method);
    stencil_index.fill(-1);
    for (int i=0; i<int(offsets.size()); ++i) {
        const auto& d=offsets[i];
        stencil_index[62+25*d[0]+5*d[1]+d[2]]=i;
    }
    std::vector<id> result;
    result.reserve(node_registry::size());
    for (auto it=node_registry::begin(); it!=node_registry::end(); ++it) result.push_back(it->first.to_id());
    std::sort(result.begin(),result.end());
    resident_blocks=result;
    return result;
}
} // namespace
} // namespace weno_amr

HPX_PLAIN_ACTION(weno_amr::receive,weno_receive_action);
HPX_PLAIN_ACTION(weno_amr::reset_mesh,weno_reset_action);
HPX_PLAIN_ACTION(weno_amr::install_send,weno_install_action);

namespace weno_amr {
namespace {
using blocks=std::map<point,std::pair<id,int>>;
struct donor {
    source owner;
    std::array<std::vector<std::pair<id,int>>,8> dest;
};
point block_coordinate(const point& c,int width) {
    return {floor_div(c[0],width),floor_div(c[1],width),floor_div(c[2],width)};
}
int offset(const point& c,const point& b,int width,int padding) {
    const int stride=width+2*padding;
    return ((c[0]-width*b[0]+padding)*stride+(c[1]-width*b[1]+padding))*stride+(c[2]-width*b[2]+padding);
}
bool valid_ghost(const point& c,const point& b,const std::vector<bool>& mask) {
    for (int d=0; d<3; ++d) if (c[d]<b[d]*INX-ghost_width || c[d]>=(b[d]+1)*INX+ghost_width) return false;
    return mask[offset(c,b,INX,ghost_width)];
}

// A restricted fine octet residing on the receiver costs zero bytes. A
// completed same-level ghost is also a replica, including physical extensions.
source find_input(const point& c,const blocks& coarse,const blocks& fine,int rank,
        const std::vector<bool>& halo,const source& fallback,const point& fallback_block) {
    const point b=block_coordinate(c,INX);
    const auto owner=coarse.find(b);
    if (owner!=coarse.end() && owner->second.second==rank)
        return {rank,owner->second.first,offset(c,b,INX,ghost_width),false};
    const point fb=block_coordinate(c,INX/2);
    const auto restricted=fine.find(fb);
    if (restricted!=fine.end() && restricted->second.second==rank)
        return {rank,restricted->second.first,offset(c,fb,INX/2,0),true};
    for (int i=-1;i<=1;++i) for (int j=-1;j<=1;++j) for (int k=-1;k<=1;++k) {
        const point p{b[0]+i,b[1]+j,b[2]+k};
        if (!valid_ghost(c,p,halo)) continue;
        const auto replica=coarse.find(p);
        if (replica!=coarse.end() && replica->second.second==rank)
            return {rank,replica->second.first,offset(c,p,INX,ghost_width),false};
    }
    if (owner!=coarse.end()) return {owner->second.second,owner->second.first,offset(c,b,INX,ghost_width),false};
    if (!valid_ghost(c,fallback_block,halo)) throw std::logic_error("Missing coarse WENO stencil cell");
    return {fallback.rank,fallback.block,offset(c,fallback_block,INX,ghost_width),false};
}

void register_routes(int level,level_plan& plan,std::vector<std::vector<write_item>>& requests) {
    const int rank=hpx::get_locality_id(), ranks=requests.size();
    std::vector<hpx::future<void>> registered;
    for (int src=0;src<ranks;++src) if (plan.sizes[src]) {
        ++plan.receive_peers;
        if (src==rank) install_send(rank,level,plan.sizes[src],std::move(requests[src]));
        else registered.push_back(hpx::async<weno_install_action>(options::all_localities[src],
            rank,level,plan.sizes[src],std::move(requests[src])));
    }
    for (auto& f : registered) f.get();
}

// The post-update entropy switch reads the first layer in all 26 directions.
// Ordinary RHS halos already supply the faces (and shock-sensor edges).
// Send only the missing energies, grouping same-level and coarse donors.
void make_energy_level(int level,const blocks& coarse,const blocks& fine,
        const unitiger_reconstruction::halo_plan& missing,const std::vector<bool>& halo) {
    const int ranks=options::all_localities.size(), rank=hpx::get_locality_id();
    const int extent=INX*(1<<level);
    auto& plan=incoming[energy_key(level)];
    plan.sizes.resize(ranks,0);
    std::vector<std::vector<write_item>> requests(ranks);
    using donor_key=std::tuple<id,int,int,unsigned char>;
    std::map<donor_key,address> shared;
    for (const auto& [block,node] : fine) {
        if (node.second!=rank) continue;
        auto& outputs=plan.receivers[node.first];
        for (const auto& dir : missing.directions) for (const auto span : dir.spans) {
            for (int cell=span.first;cell<span.first+span.count;++cell) {
                point x{INX*block[0]+cell/(pitch*pitch)-ghost_width,
                    INX*block[1]+(cell/pitch)%pitch-ghost_width,INX*block[2]+cell%pitch-ghost_width};
                unsigned char walls=0;
                for (int d=0;d<3;++d) {
                    if (x[d]<0 || x[d]>=extent) {
                        walls |= 1u<<(2*d+(x[d]>=extent));
                        x[d]=std::clamp(x[d],0,extent-1);
                    }
                }
                // All MMS physical ghost averages are prescribed analytically.
                // They require no sender or scalar packet, even at corners.
                if (walls && opts().problem==AMR_MMS) {
                    outputs.push_back({cell,{-2,0}});
                    continue;
                }
                point b=block_coordinate(x,INX);
                auto owner=fine.find(b);
                int child=-1;
                // Any stage-current local face halo containing the projected
                // donor already has its energy and momenta. Such a replica can
                // supply several missing edge/corner cells without a parcel.
                if (owner==fine.end() || owner->second.second!=rank) {
                    bool found=false;
                    for (int i=-1;i<=1 && !found;++i)
                    for (int j=-1;j<=1 && !found;++j)
                    for (int k=-1;k<=1 && !found;++k) {
                        const point candidate{b[0]+i,b[1]+j,b[2]+k};
                        if (!valid_ghost(x,candidate,halo)) continue;
                        const auto replica=fine.find(candidate);
                        if (replica!=fine.end() && replica->second.second==rank) {
                            owner=replica; b=candidate; found=true;
                        }
                    }
                }
                if (owner==fine.end()) {
                    const point parent=block_coordinate(x,2);
                    // Every WENO1 sibling uses its parent's energy. At a
                    // rotating wall the correction also needs its fine position.
                    if (method!=scheme::weno1 || walls)
                        child=(x[0]&1)+2*(x[1]&1)+4*(x[2]&1);
                    x=parent; b=block_coordinate(x,INX);
                    owner=coarse.find(b);
                    if (owner==coarse.end()) throw std::logic_error("Missing final-stage energy donor");
                }
                const auto [owner_id,src]=owner->second;
                const int c=offset(x,b,INX,ghost_width);
                const auto [it,added]=shared.try_emplace({owner_id,c,child,walls},address{src,plan.sizes[src]});
                if (added) {
                    requests[src].push_back({owner_id,c,child,plan.sizes[src]++,false,walls});
                }
                outputs.push_back({cell,it->second});
            }
        }
    }
    register_routes(energy_key(level),plan,requests);
}

void make_level(int level,const blocks& coarse,const blocks& fine,
        const std::vector<bool>& halo) {
    const int rank=hpx::get_locality_id(), ranks=options::all_localities.size();
    const int extent=1<<level;
    std::map<point,donor> donors;
    for (const auto& item : fine) {
        const auto& b=item.first;
        const auto& [block,owner]=item.second;
        if (owner!=rank) continue;
        for (const auto dir : geo::direction::full_set()) {
            const point peer{b[0]+int(dir[0]),b[1]+int(dir[1]),b[2]+int(dir[2])};
            if (std::any_of(peer.begin(),peer.end(),[=](int n){return n<0||n>=extent;}) || fine.count(peer)) continue;
            for (const auto span : hydro_packet(dir,trace_faces(node_location(block))).spans) for (int c=span.first; c<span.first+span.count; ++c) {
                point x{INX*b[0]+c/(pitch*pitch)-ghost_width,INX*b[1]+(c/pitch)%pitch-ghost_width,
                        INX*b[2]+c%pitch-ghost_width};
                const point parent=block_coordinate(x,2), pb=block_coordinate(parent,INX);
                auto [it,inserted]=donors.try_emplace(parent);
                if (inserted) {
                    const auto owner_node=coarse.find(pb);
                    if (owner_node==coarse.end())
                        throw std::runtime_error("WENO prolongation requires a 2:1 balanced face/edge/corner neighborhood");
                    it->second.owner={owner_node->second.second,owner_node->second.first,offset(parent,pb,INX,ghost_width),false};
                }
                const int child=(x[0]-2*parent[0])+2*(x[1]-2*parent[1])+4*(x[2]-2*parent[2]);
                it->second.dest[child].push_back({block,c});
            }
        }
    }
    if (donors.empty()) return;
    std::vector<parent_cost> costs;
    std::map<point,int> named;
    std::vector<source> inputs;
    std::vector<int> prices;
    for (const auto& [c,don] : donors) {
        int children=0;
        for (const auto& dest : don.dest) if (!dest.empty()) ++children;
        costs.push_back({don.owner.rank==rank ? 0 : children,{}});
        // A local donor supplies all its children without a parcel. It needs
        // no extra inputs at this receiver and never enters the cut graph.
        if (don.owner.rank==rank) continue;
        for (const auto& d : offsets) {
            const point x{c[0]+d[0],c[1]+d[1],c[2]+d[2]};
            auto [it,inserted]=named.try_emplace(x,inputs.size());
            if (inserted) {
                inputs.push_back(find_input(x,coarse,fine,rank,halo,don.owner,block_coordinate(c,INX)));
                prices.push_back(inputs.back().rank!=rank);
            }
            costs.back().inputs.push_back(it->second);
        }
    }
    const auto at_receiver=inputs.empty() ? std::vector<bool>(costs.size(),false) : receiver_parents(costs,prices);
    auto& plan=incoming[level];
    plan.sizes.resize(ranks,0);
    std::vector<std::vector<write_item>> requests(ranks);
    auto request=[&](const source& src,int child) {
        const int slot=plan.sizes[src.rank]++;
        requests[src.rank].push_back({src.block,src.cell,child,slot,src.restricted});
        return address{src.rank,slot};
    };
    std::vector<address> cached(inputs.size(),address{-1,-1});
    int i=0;
    for (const auto& [c,don] : donors) {
        parent_interpolation receiver;
        if (at_receiver[i]) {
            // Match grid::set_coordinates at the authoritative coarse block,
            // including the order of operations for non-dyadic box sizes.
            const double scale=grid::get_scaling_factor();
            const double h=std::ldexp(2.0*scale/INX,1-level);
            for (int d=0; d<3; ++d) {
                const int block=floor_div(c[d],INX);
                const double xmin=scale*(std::ldexp(2.0*block,1-level)-1.0);
                receiver.position[d]=(double(c[d]-block*INX)+0.5)*h+xmin;
            }
            receiver.outputs.fill(-1);
            for (int ix : costs[i].inputs) {
                if (cached[ix].slot<0) cached[ix]=request(inputs[ix],-1);
                receiver.data.push_back(cached[ix]);
            }
        }
        for (int oct=0;oct<8;++oct) if (!don.dest[oct].empty()) {
            address a;
            if (at_receiver[i]) {
                receiver.outputs[oct]=plan.computed_cells++;
                a=address{-1,receiver.outputs[oct]};
            } else a=request(don.owner,oct);
            for (const auto& [block,cell] : don.dest[oct]) plan.receivers[block].push_back({cell,a});
        }
        if (at_receiver[i]) plan.parents.push_back(std::move(receiver));
        ++i;
    }
    register_routes(level,plan,requests);
}

// Mesh construction has the complete tree on the root. The usual sparse
// neighborhood sent to a peer need not contain its neighbors' children.
face_map leaf_trace_faces(const std::map<int,blocks>& levels) {
    face_map result;
    if (opts().hydro_face_exchange!="traces" || method==scheme::weno1) return result;
    for (const auto& [level,nodes] : levels) {
        const auto children=levels.find(level+1);
        const auto leaf=[&](const point& p) {
            return children==levels.end() || !children->second.count({2*p[0],2*p[1],2*p[2]});
        };
        for (const auto& [p,owner] : nodes) {
            if (!leaf(p)) continue;
            unsigned char mask=0;
            for (int face=0;face<6;++face) {
                point other=p;
                other[face/2] += (face%2) ? 1 : -1;
                if (nodes.count(other) && leaf(other)) mask |= 1u<<face;
            }
            if (mask) result.emplace(owner.first,mask);
        }
    }
    return result;
}
unsigned mask_for(const face_map& map,id block) {
    const auto it=map.find(block);
    return it==map.end() ? 0 : it->second;
}
void make_plan(mesh m,std::vector<unsigned char> masks) {
    m[hpx::get_locality_id()]=std::move(resident_blocks);
    std::map<int,blocks> levels;
    for (int rank=0;rank<int(m.size());++rank) for (id block : m[rank]) {
        const node_location loc(block);
        levels[loc.level()][point{int(loc[0]),int(loc[1]),int(loc[2])}]={block,rank};
    }
    known_trace_faces.clear();
    if (m.size()==1) known_trace_faces=leaf_trace_faces(levels);
    else if (!masks.empty()) {
        std::size_t i=0;
        for (const auto& rank : m) for (id block : rank) {
            const auto faces=masks.at(i++);
            if (faces) known_trace_faces.emplace(block,faces);
        }
        if (i!=masks.size()) throw std::logic_error("Incorrect WENO face topology size");
    }
    // Only use halo replicas guaranteed present on every possible donor block.
    const unsigned guaranteed=opts().hydro_face_exchange=="traces" ? 63u : 0u;
    std::vector<bool> halo(pitch*pitch*pitch);
    for (const auto dir : geo::direction::full_set())
        for (auto span : hydro_packet(dir,guaranteed).spans) std::fill_n(halo.begin()+span.first,span.count,true);
    const bool low_order=method==scheme::weno1 || method==scheme::weno2;
    const unitiger_reconstruction::halo_plan missing(method,INX,ghost_width,opts().hydro_riemann=="hllc-shock",true);
    const blocks empty;
    const int rank=hpx::get_locality_id();
    for (const auto& [level,fine] : levels) {
        if (std::none_of(fine.begin(),fine.end(),[rank](const auto& n) {return n.second.second==rank;})) continue;
        const blocks& coarse=level ? levels.at(level-1) : empty;
        if (level) make_level(level,coarse,fine,halo);
        if (low_order) make_energy_level(level,coarse,fine,missing,halo);
    }
}
} // namespace
} // namespace weno_amr

HPX_PLAIN_ACTION(weno_amr::make_plan,weno_plan_action);
namespace weno_amr {

unsigned trace_faces(const node_location& loc) {
    return mask_for(known_trace_faces,loc.to_id());
}

const unitiger_reconstruction::halo_direction& hydro_packet(const geo::direction& dir,unsigned faces) {
    static const unitiger_reconstruction::halo_catalog catalog(
        unitiger_reconstruction::parse_scheme(opts().hydro_reconstruction),INX,grid::configured_ghost_width(),
        opts().hydro_riemann=="hllc-shock",opts().hydro_face_exchange=="traces");
    return catalog.packet(dir,faces);
}

void register_counters() {
    const auto sample = [](std::atomic<std::uint64_t>& counter, bool reset) -> std::int64_t {
        return reset ? counter.exchange(0,std::memory_order_relaxed) : counter.load(std::memory_order_relaxed);
    };
    const auto add = [sample](const char* name,std::atomic<std::uint64_t>& counter,const char* description) {
        hpx::performance_counters::install_counter_type(name,[sample,&counter](bool reset) {
            return sample(counter,reset);
        },description);
    };
    add("/octotiger/weno-energy-bytes",energy_bytes,"Scalar final-stage energy halo payload bytes");
    add("/octotiger/weno-energy-parcels",energy_parcels,"Remote final-stage scalar energy halo packets");
    add("/octotiger/weno-amr-parcels",parcels_sent,"Remote WENO coarse/fine stage packets sent");
    add("/octotiger/weno-amr-coarse-bytes",raw_bytes,"Payload bytes sent as coarse conserved cell averages");
    add("/octotiger/weno-amr-child-bytes",child_bytes,"Payload bytes sent as prolonged child averages");
    hpx::performance_counters::install_counter_type("/octotiger/weno-amr-traffic", [sample](bool reset) {
        return std::vector<std::int64_t>{sample(parcels_sent,reset), sample(raw_bytes,reset),
            sample(child_bytes,reset), sample(energy_parcels,reset), sample(energy_bytes,reset)};
    }, "Remote coarse/fine messages, coarse bytes, prolonged child bytes, final energy messages and final energy bytes");
}

void rebuild() {
    const auto& ranks=options::all_localities;
    const auto gen=generation+1;
    if (ranks.size()==1) {
        reset_mesh(gen);
        make_plan(mesh(1),{});
        return;
    }
    std::vector<hpx::future<std::vector<id>>> parts;
    for (const auto& where : ranks) parts.push_back(hpx::async<weno_reset_action>(where,gen));
    mesh m;
    for (auto& f : parts) m.push_back(f.get());
    std::map<int,blocks> levels;
    for (int r=0;r<int(m.size());++r) for (id b : m[r]) {
        const node_location loc(b);
        levels[loc.level()][{int(loc[0]),int(loc[1]),int(loc[2])}]={b,r};
    }
    const auto faces=leaf_trace_faces(levels);
    std::vector<hpx::future<void>> plans;
    for (int r=0;r<int(ranks.size());++r) {
        // Send each receiver just the relevant remote block IDs. Its local
        // registry already identifies resident same-level and restricted inputs.
        std::vector<std::set<id>> boundary(ranks.size());
        auto scan=[&](int level,const point& p,int radius) {
            const auto& nodes=levels.at(level);
            for (int i=-radius;i<=radius;++i) for (int j=-radius;j<=radius;++j) for (int k=-radius;k<=radius;++k) {
                auto n=nodes.find({p[0]+i,p[1]+j,p[2]+k});
                if (n!=nodes.end() && n->second.second!=r)
                    boundary[n->second.second].insert(n->second.first);
            }
        };
        if (ranks.size()>1) for (id b : m[r]) {
            const node_location loc(b);
            if (!loc.level()) continue;
            const point pos{int(loc[0]),int(loc[1]),int(loc[2])};
            scan(loc.level(),pos,1);
            // Maximum protrusion of a CWENO4 parent + axial donor is 4.
            scan(loc.level()-1,block_coordinate(pos,2),(INX+3)/INX);
        }
        mesh neighbors(ranks.size());
        for (int a=0;a<int(ranks.size());++a) neighbors[a].assign(boundary[a].begin(),boundary[a].end());
        std::vector<unsigned char> masks;
        if (!faces.empty()) {
            for (int a=0;a<int(ranks.size());++a)
                for (id b : a==r ? m[a] : neighbors[a]) masks.push_back(mask_for(faces,b));
        }
        plans.push_back(hpx::async<weno_plan_action>(ranks[r],std::move(neighbors),std::move(masks)));
    }
    for (auto& f : plans) f.get();
}

namespace {
// Apply each physical face in x/y/z order at its own rotating wall speed.
// A first-layer reflected point and its outflow copy have the same donor.
double donor_energy(const grid& g,const write_item& rec,const double* family,double time) {
    const auto field=[&](int f) {
        return family ? family[8*f+rec.child] : double(g.get_field(f)[rec.cell]);
    };
    double energy=field(egas_i);
    if (!rec.walls) return energy;
    const double h=g.get_dx()*(rec.child<0 ? 1.0 : 0.5);
    std::array<double,3> pos;
    for (int d=0;d<3;++d) {
        pos[d]=g.get_X()[d][rec.cell];
        if (rec.child>=0) pos[d]+=((rec.child>>d)&1 ? 0.5 : -0.5)*h;
    }
    if (opts().problem==AMR_ADVECTION && (rec.walls&1) && opts().inflow_bc && !opts().reflect_bc)
        return amr_advection_inflow_energy(pos[0]-h,pos[1],pos[2],time,h);
    const double rho=field(rho_i), omega=grid::get_omega();
    for (int d=0;d<3;++d) {
        const int mask=(rec.walls>>(2*d))&3;
        if (!mask) continue;
        const int sign=mask==1 ? -1 : 1;
        pos[d]+=sign*h;
        const double wall=d==0 ? -omega*pos[1]*rho : d==1 ? omega*pos[0]*rho : 0.;
        const double before=field(sx_i+d);
        const double after=unitiger_reconstruction::wall_momentum(before,wall,sign,opts().reflect_bc,opts().inflow_bc);
        energy=unitiger_reconstruction::wall_energy(energy,rho,before,after);
    }
    return energy;
}

void publish(const node_location& loc,std::size_t cycle,const grid* g,const std::vector<real>* restriction,bool energy=false,double time=0.0) {
    const auto it=outgoing.by_block.find({loc.to_id(),energy ? 2 : int(restriction!=nullptr)});
    if (it==outgoing.by_block.end()) return;
    const int nf=opts().n_fields, rank=hpx::get_locality_id();
    std::unique_ptr<double[]> family;
    for (const auto& job : it->second) {
        auto& route=outgoing.lists[job.route];
        packet payload;
        {
            std::lock_guard<hpx::spinlock> guard(lock);
            auto& stage=route.epochs[cycle];
            if (!stage.payload.size()) stage.payload=fresh(route.size,fields(route.level));
            payload=stage.payload;
        }
        int last_cell=-1;
        for (const auto& rec : job.values) {
            const bool need_family=rec.child>=0 && (!energy || method!=scheme::weno1);
            if (need_family && last_cell!=rec.cell) {
                if (!family) family=family_buffer(nf);
                g->get_weno_family(rec.cell,family.get());
                last_cell=rec.cell;
            }
            if (energy) {
                payload.data()[rec.slot]=donor_energy(*g,rec,need_family ? family.get() : nullptr,time);
                continue;
            }
            auto* dest=payload.data()+nf*rec.slot;
            if (restriction) {
                for (int f=0;f<nf;++f) dest[f]=(*restriction)[f*(INX*INX*INX/8)+rec.cell];
            } else if (rec.child<0) {
                for (int f=0;f<nf;++f) dest[f]=g->get_field(f)[rec.cell];
            } else {
                for (int f=0;f<nf;++f) dest[f]=family[8*f+rec.child];
            }
        }
        {
            std::lock_guard<hpx::spinlock> guard(lock);
            auto& stage=route.epochs.at(cycle);
            if (++stage.arrivals<route.blocks) continue;
            route.epochs.erase(cycle);
        }
        if (route.destination==rank) receive(generation,rank,route.level,cycle,std::move(payload));
        else {
            if (energy) {
                energy_parcels.fetch_add(1,std::memory_order_relaxed);
                energy_bytes.fetch_add(std::uint64_t(route.size)*sizeof(double),std::memory_order_relaxed);
            } else {
                parcels_sent.fetch_add(1,std::memory_order_relaxed);
                raw_bytes.fetch_add(std::uint64_t(route.raw)*nf*sizeof(double),std::memory_order_relaxed);
                child_bytes.fetch_add(std::uint64_t(route.size-route.raw)*nf*sizeof(double),std::memory_order_relaxed);
            }
            hpx::post<weno_receive_action>(options::all_localities[route.destination],
                generation,rank,route.level,cycle,std::move(payload));
        }
    }
}
} // namespace

void publish_restriction(const node_location& loc,std::size_t cycle,const std::vector<real>& restriction) {
    publish(loc,cycle,nullptr,&restriction);
}
void publish_coarse(const node_location& loc,std::size_t cycle,const grid& g) {
    publish(loc,cycle,&g,nullptr);
}
// AMR_TEST measures only same-domain ghost cells actually filled by a
// coarse/fine route. The plan already excludes physical and same-level ghosts.
std::pair<real,real> amr_error(const node_location& loc,grid& g) {
    const auto l=incoming.find(loc.level());
    if (l==incoming.end()) return {0.0,0.0};
    const auto b=l->second.receivers.find(loc.to_id());
    if (b==l->second.receivers.end()) return {0.0,0.0};
    const auto& x=g.get_X();
    const auto& rho=g.get_field(rho_i);
    const real h=g.get_dx(), dv=h*h*h;
    real error=0.0;
    std::FILE* file=std::fopen("error.txt","a");
    for (const auto& entry : b->second) {
        const int c=entry.cell;
        const real exact=amr_test_analytic(x[0][c],x[1][c],x[2][c]);
        const real difference=rho[c]-exact;
        error+=difference*difference*dv;
        if (file) std::fprintf(file,"%e %e %e\n",double(x[1][c]),double(exact),double(rho[c]));
    }
    if (file) std::fclose(file);
    return {error,dv*b->second.size()};
}

namespace {
void fill(int key,const node_location& loc,std::size_t cycle,grid& g,double time=0.0) {
    const auto l=incoming.find(key);
    if (l==incoming.end()) return;
    const auto b=l->second.receivers.find(loc.to_id());
    if (b==l->second.receivers.end()) return;
    std::shared_ptr<receive_stage> stage;
    if (l->second.receive_peers) {
        {
            std::lock_guard<hpx::spinlock> guard(lock);
            stage=stage_for(key,cycle);
        }
        stage->ready.get();
    }
    if (key<0) {
        auto& e=g.get_field(egas_i);
        std::shared_ptr<const amr_mms::snapshot> exact;
        for (const auto& rec : b->second) {
            if (rec.value.rank==-2) {
                if (!exact) exact=amr_mms::sample(g.get_dx(),time);
                const auto& x=g.get_X();
                e[rec.cell]=exact->field(egas_i)[exact->index(x[0][rec.cell],x[1][rec.cell],x[2][rec.cell])];
            } else e[rec.cell]=*values(*stage,rec.value,1);
        }
    } else {
        const int nf=opts().n_fields;
        for (const auto& rec : b->second) {
            const auto* v=values(*stage,rec.value,nf);
            for (int f=0;f<nf;++f) g.get_field(f)[rec.cell]=v[f];
        }
    }
    if (stage) {
        std::lock_guard<hpx::spinlock> guard(lock);
        if (--stage->readers==0) received.erase({key,cycle});
    }
}
} // namespace

void complete_dual_energy(const node_location& loc,std::size_t cycle,grid& g,double time) {
    publish(loc,cycle,&g,nullptr,true,time);
    fill(energy_key(loc.level()),loc,cycle,g,time);
}
void fill_fine(const node_location& loc,std::size_t cycle,grid& g) {
    fill(loc.level(),loc,cycle,g);
}
} // namespace weno_amr
#endif

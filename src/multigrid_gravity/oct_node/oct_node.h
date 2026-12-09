#pragma once
#include "../comm.h"
#include "child_index.h"
#include <array>
#include <memory>
#include <vector>

namespace octotiger::multigrid { struct mesh_block; }

namespace octotiger::multigrid::detail {
// Tree topology is replicated. Numeric fields exist only on each block's owner.
// Roots and descendants share a traversal-ordered list of this rank's blocks.
class OctNode {
    std::array<std::unique_ptr<OctNode>, OCT_NCHILD> children;
    std::array<OctNode*, OCT_NSIB> siblings{};
    OctNode* parent = nullptr;
    Vector<int, 3> location = 0;
    int level = 0, owner = -1, id = 0;
    unsigned char refine = 0;

    static OctNode* root;
    static std::vector<OctNode*> local_nodes;
    static int count, max_level, max_allowed;

    void mark_neighbors();
    void destroy_child(int);
    bool apply_flags();
    void distribute(int& ordinal);
    void cache_local_nodes();
    void gather_flags(std::vector<unsigned char>* flags);
    void restore_flags(unsigned char const*& flags);
    void enforce_nesting(int target);
    void check_mesh_balance() const;
protected:
    virtual OctNode* new_octnode() const = 0;
    virtual void set_refine_flags() = 0;
    virtual void create_child(ChildIndex const&);
    static bool check_for_refine();
    static OctNode** get_local_node_ptr() { return local_nodes.data(); }
public:
    OctNode() = default;
    virtual ~OctNode();
    virtual void init();
    OctNode(OctNode const&) = delete;
    OctNode& operator=(OctNode const&) = delete;

    int get_level() const { return level; }
    Vector<int, 3> const& get_location() const { return location; }
    int proc() const { return owner; }
    // MPI identifies the destination rank separately, so this ID is rank-local.
    int get_id() const { return id; }
    OctNode* get_parent() const { return parent; }
    OctNode* get_sibling(int face) const { return siblings[face]; }
    OctNode* get_child(ChildIndex const& c) const { return children[c].get(); }
    ChildIndex my_child_index() const { return {location[0]&1, location[1]&1, location[2]&1}; }

    bool is_phys_bound(OctFace) const;
    bool is_real_bound(OctFace face) const { return siblings[face] != nullptr; }
    bool is_amr_bound(OctFace face) const { return !is_real_bound(face) && !is_phys_bound(face); }
    bool get_refine_flag(ChildIndex const& c) const { return refine & (1u << c); }
    void set_refine_flag(ChildIndex const& c, bool value) {
        if (value) refine |= 1u << c;
        else refine &= ~(1u << c);
    }
    static OctNode* get_root() { return root; }
    static int get_max_level() { return max_level; }
    static int get_node_cnt() { return count; }
    static int get_local_node_cnt() { return static_cast<int>(local_nodes.size()); }
    static OctNode* get_local_node(int i) { return local_nodes[i]; }
    static void set_max_level_allowed(int limit);
    static int get_max_level_allowed() { return max_allowed; }
    void compute_distribution();
    void import_mesh(std::vector<mesh_block> const& local);
    void refine_uniformly();
    void find_local_nodes();
};
}

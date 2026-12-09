#include "oct_node.h"
#include "octotiger/gravity/multigrid_mesh.hpp"
#include "../tag.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace octotiger::multigrid::detail {
OctNode* OctNode::root = nullptr;
std::vector<OctNode*> OctNode::local_nodes;
int OctNode::count = 0, OctNode::max_level = 0, OctNode::max_allowed = 0;

void OctNode::set_max_level_allowed(int limit) {
    // The finest field's signed integer index includes one guard on both sides.
    if (limit < 0 || limit >= 31 ||
        (std::int64_t(OCTOTIGER_GRIDDIM + 1) << limit) >= std::numeric_limits<int>::max())
        throw std::invalid_argument("Multigrid refinement level exceeds the coordinate range");
    max_allowed = limit;
}

void OctNode::init() {
    if (root) throw std::logic_error("A multigrid tree is already active");
    root = this;
    count = 1;
    max_level = 0;
    owner = 0;
}

OctNode::~OctNode() {
    if (root == this) {
        root = nullptr;
        std::vector<OctNode*>().swap(local_nodes);
        max_level = count = 0;
    }
}

bool OctNode::is_phys_bound(OctFace face) const {
    int boundary = (face & 1) ? (1 << level) - 1 : 0;
    return location[face / 2] == boundary;
}

void OctNode::create_child(ChildIndex const& c) {
    assert(!children[c]);
    if (count == std::numeric_limits<int>::max())
        throw std::length_error("Multigrid tree exceeds the supported block count");
    auto& child = children[c];
    child.reset(new_octnode());
    child->level = level + 1;
    child->parent = this;
    child->location = location * 2 + c.vector();
    for (int dim = 0; dim < 3; ++dim) {
        int outer_face = 2 * dim + ((int(c) >> dim) & 1);
        int inner_face = invert(outer_face);
        int reflected = int(c) ^ (1 << dim);
        OctNode* inner = get_child(reflected);
        OctNode* outer = siblings[outer_face] ? siblings[outer_face]->get_child(reflected) : nullptr;
        child->siblings[inner_face] = inner;
        child->siblings[outer_face] = outer;
        if (inner) inner->siblings[outer_face] = child.get();
        if (outer) outer->siblings[inner_face] = child.get();
    }
    ++count;
    max_level = std::max(max_level, level + 1);
}

void OctNode::destroy_child(int i) {
    auto& child = children[i];
    for (int j = 0; j < OCT_NCHILD; ++j)
        if (child->children[j]) child->destroy_child(j);
    for (int f = 0; f < OCT_NSIB; ++f)
        if (auto* s = child->siblings[f]) s->siblings[invert(f)] = nullptr;
    child.reset();
    --count;
}

void OctNode::distribute(int& ordinal) {
    // Balance contiguous segments in the original Morton/pre-order traversal.
    auto nproc = MPI_size();
    owner = static_cast<int>(std::int64_t(ordinal) * nproc / count);
    auto first = (std::int64_t(owner) * count + nproc - 1) / nproc;
    id = static_cast<int>(ordinal - first);
    ++ordinal;
    max_level = std::max(max_level, level);
    for (auto& child : children) if (child) child->distribute(ordinal);
}

void OctNode::compute_distribution() {
    assert(this == root);
    int const largest_group = 1 + (count - 1) / MPI_size();
    if (std::int64_t(largest_group) * tags_per_node - 1 > mpi_tag_upper_bound())
        throw std::length_error("Multigrid block count exceeds MPI_TAG_UB on this communicator");
    int ordinal = 0;
    max_level = 0;
    distribute(ordinal);
}

void OctNode::refine_uniformly() {
    if (level == max_allowed) return;
    if (this == root) {
        // Reject an unaddressable tree before allocating the replicated topology.
        std::int64_t total = 1;
        for (int depth = 0; depth < max_allowed; ++depth) {
            total = 1 + OCT_NCHILD * total;
            auto largest_group = 1 + (total - 1) / MPI_size();
            if (total > std::numeric_limits<int>::max() ||
                largest_group * tags_per_node - 1 > mpi_tag_upper_bound())
                throw std::length_error("Uniform multigrid tree exceeds the MPI block address range");
        }
    }
    for (int c = 0; c < OCT_NCHILD; ++c) {
        create_child(c);
        children[c]->refine_uniformly();
    }
}

void OctNode::cache_local_nodes() {
    if (owner == MPI_rank()) local_nodes.push_back(this);
    for (auto& child : children) if (child) child->cache_local_nodes();
}

void OctNode::find_local_nodes() {
    assert(this == root);
    local_nodes.clear();
    local_nodes.reserve(1 + (count - 1) / MPI_size());
    cache_local_nodes();
}

void OctNode::gather_flags(std::vector<unsigned char>* flags) {
    if (level == max_allowed) return;
    refine = 0;
    if (owner == MPI_rank()) set_refine_flags();
    if (flags) flags->push_back(refine);
    for (auto& child : children) if (child) child->gather_flags(flags);
}

void OctNode::restore_flags(unsigned char const*& flags) {
    if (level == max_allowed) return;
    refine = *flags++;
    for (auto& child : children) if (child) child->restore_flags(flags);
}

void OctNode::mark_neighbors() {
    // Keep the 2:1 nesting across faces, edges and corners. Moving one
    // octant can cross a parent face, in which case its sibling owns it.
    int here = my_child_index();
    bool has_children = false;
    for (int c = 0; c < OCT_NCHILD; ++c) {
        has_children |= bool(children[c]);
        if (!get_refine_flag(c)) continue;
        for (int mask = 1; mask < OCT_NCHILD; ++mask) {
            OctNode* neighbor = parent;
            for (int d = 0; d < 3; ++d) {
                int axis = 1 << d;
                if (!(mask & axis) || ((here ^ c) & axis)) continue;
                int face = 2 * d + ((c >> d) & 1);
                if (!is_phys_bound(face)) {
                    neighbor = neighbor->siblings[face];
                    if (!neighbor) throw std::logic_error("Improperly nested multigrid tree");
                }
            }
            neighbor->set_refine_flag(here ^ mask, true);
        }
    }
    if (refine || has_children) parent->set_refine_flag(here, true);
}

void OctNode::enforce_nesting(int target) {
    if (level == target) {
        mark_neighbors();
    } else {
        for (auto& child : children) if (child) child->enforce_nesting(target);
    }
}

bool OctNode::apply_flags() {
    if (level == max_allowed) return false;
    bool changed = false;
    for (int c = 0; c < OCT_NCHILD; ++c) {
        if (get_refine_flag(c)) {
            if (children[c]) changed |= children[c]->apply_flags();
            else {
                create_child(c);
                changed = true;
            }
        } else if (children[c]) {
            destroy_child(c);
            changed = true;
        }
    }
    return changed;
}

bool OctNode::check_for_refine() {
    if (!max_allowed) return false;
    // One packed byte per refinable block. After this collective each rank
    // can enforce every level's nesting from identical topology and flags.
    if (MPI_size() > 1) {
        std::vector<unsigned char> flags;
        flags.reserve(count);
        root->gather_flags(&flags);
        MPI_Allreduce(MPI_IN_PLACE, flags.data(), static_cast<int>(flags.size()),
            MPI_UNSIGNED_CHAR, MPI_BOR, mpi_comm());
        unsigned char const* cursor = flags.data();
        root->restore_flags(cursor);
    } else {
        root->gather_flags(nullptr);
    }
    for (int level = max_level; level > 0; --level) root->enforce_nesting(level);
    return root->apply_flags();
}
// A partition may reside on any communicator rank. Only its extent and one
// refinement bit per block are needed to replay the exact global preorder.
void OctNode::import_mesh(std::vector<mesh_block> const& local) {
    assert(this == root);
    constexpr int limit = std::numeric_limits<int>::max();
    const int nproc = MPI_size();
    const int rank = MPI_rank();
    std::array<int, 2> extent{0, 0};
    if (!local.empty()) {
        const auto first = local.front().position;
        const auto size = local.size();
        if (first < 0 || first >= limit || size > std::size_t(limit - first)) {
            extent[1] = -1;
        } else {
            extent = {static_cast<int>(first), static_cast<int>(size)};
            for (int i = 0; i < extent[1]; ++i) {
                if (local[i].position != first + i) {
                    extent[1] = -1;
                    break;
                }
            }
        }
    }
    // Encode local input errors before the first collective so no rank can
    // exit while its peers wait for the packed refinement flags.
    using Extent = std::array<int, 2>;
    std::unique_ptr<Extent[]> extents(new Extent[nproc]);
    for (int r = 0; r < nproc; ++r) poison_numeric(extents[r].data(), 2);
    if (nproc == 1) extents[0] = extent;
    else MPI_Allgather(extent.data(), 2, MPI_INT, extents.get(), 2, MPI_INT, mpi_comm());

    std::vector<int> owners;
    owners.reserve(nproc);
    std::unique_ptr<int[]> bytes(allocate_numeric<int>(2 * std::size_t(nproc)));
    int* offsets = bytes.get() + nproc;
    for (int r = 0; r < nproc; ++r) {
        const int size = extents[r][1];
        if (size < 0) throw std::invalid_argument("Multigrid local mesh positions must be contiguous and ordered");
        if (std::int64_t(size) * tags_per_node - 1 > mpi_tag_upper_bound())
            throw std::length_error("Supplied multigrid partition exceeds MPI_TAG_UB");
        bytes[r] = size ? 1 + (size - 1) / 8 : 0;
        if (size != 0) owners.push_back(r);
        else offsets[r] = 0;
    }
    std::sort(owners.begin(), owners.end(), [&](int a, int b) { return extents[a][0] < extents[b][0]; });
    int total = 0, packed_size = 0;
    for (int r : owners) {
        auto [first, size] = extents[r];
        if (first != total) throw std::invalid_argument("Multigrid mesh partitions overlap or leave a gap");
        total += size;
        offsets[r] = packed_size;
        packed_size += bytes[r];
    }
    if (total == 0) throw std::invalid_argument("Multigrid mesh has no root");
    std::unique_ptr<unsigned char[]> flags(allocate_numeric<unsigned char>(packed_size));
    for (int b = 0; b < bytes[rank]; ++b) {
        const int start = 8 * b;
        unsigned char packed = 0;
        const int bits = std::min(8, extent[1] - start);
        for (int bit = 0; bit < bits; ++bit)
            packed |= static_cast<unsigned char>(local[start + bit].refined << bit);
        flags[offsets[rank] + b] = packed;
    }
    if (nproc > 1) MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_UNSIGNED_CHAR, flags.get(),
        bytes.get(), offsets, MPI_UNSIGNED_CHAR, mpi_comm());

    local_nodes.reserve(local.size());
    int position = 0;
    std::size_t partition = 0;
    auto build = [&](auto&& self, OctNode& node) -> void {
        if (position == total)
            throw std::invalid_argument("Multigrid mesh ends inside a refined block");
        int r = owners[partition];
        if (position == extents[r][0] + extents[r][1]) r = owners[++partition];
        node.owner = r;
        node.id = position++ - extents[r][0];
        if (r == rank) local_nodes.push_back(&node);
        if ((flags[offsets[r] + node.id / 8] >> (node.id % 8)) & 1) {
            if (node.level == max_level) set_max_level_allowed(node.level + 1);
            for (int c = 0; c < OCT_NCHILD; ++c) {
                node.create_child(c);
                self(self, *node.children[c]);
            }
        }
    };
    build(build, *this);
    if (position != total)
        throw std::invalid_argument("Multigrid mesh has entries after the root subtree");
    check_mesh_balance();
}

void OctNode::check_mesh_balance() const {
    if (!children[0]) return;
    // A block that has children requires a same-level neighborhood for the
    // coarse/fine potential interpolation, including edges and corners.
    const int width = 1 << level;
    for (int z = -1; z <= 1; ++z) {
        if (location[2] + z < 0 || location[2] + z >= width) continue;
        for (int y = -1; y <= 1; ++y) {
            if (location[1] + y < 0 || location[1] + y >= width) continue;
            for (int x = -1; x <= 1; ++x) {
                if (location[0] + x < 0 || location[0] + x >= width) continue;
                auto* neighbor = this;
                if (x) neighbor = neighbor->siblings[x > 0];
                if (y && neighbor) neighbor = neighbor->siblings[2 + (y > 0)];
                if (z && neighbor) neighbor = neighbor->siblings[4 + (z > 0)];
                if (!neighbor) throw std::invalid_argument("Multigrid mesh violates 2:1 proper nesting");
            }
        }
    }
    for (auto const& child : children) child->check_mesh_balance();
}
}

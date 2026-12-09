#pragma once
#include <cassert>

namespace octotiger::multigrid::detail {
// Slot offsets for four six-face smoother exchanges and the remaining
// face- or octant-indexed operations on a single destination block.
enum : int {
    TAG_RELAX = 0, TAG_PHI = 24, TAG_CHILD = 30, TAG_COARSE = 38,
    TAG_VDOWN = 46, TAG_DPHI = 54, TAG_FORCE = 60, tags_per_node = 66
};
inline int tag_gen(int kind, int node, int index, int subcycle = 0) {
    assert(index >= 0 && index < 8 && subcycle >= 0 && subcycle < 4);
    return node * tags_per_node + kind + 6 * subcycle + index;
}
}

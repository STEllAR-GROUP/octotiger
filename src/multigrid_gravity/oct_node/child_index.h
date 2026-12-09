#pragma once
#include "../vector.h"
#include "oct_face.h"

namespace octotiger::multigrid::detail {
inline constexpr int OCT_NCHILD = 8;
class ChildIndex {
    int index = 0;
public:
    ChildIndex(int value) : index(value) {}
    ChildIndex(int x, int y, int z) : index(x | (y << 1) | (z << 2)) {}
    operator int() const { return index; }
    int get_x() const { return index & 1; }
    int get_y() const { return (index >> 1) & 1; }
    int get_z() const { return (index >> 2) & 1; }
    Vector<int, 3> vector() const {
        Vector<int, 3> result;
        result[0] = get_x(); result[1] = get_y(); result[2] = get_z();
        return result;
    }
    Vector<int, 3> vec() const { return vector(); }
};
}

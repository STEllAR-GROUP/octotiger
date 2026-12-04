#pragma once
namespace octotiger::multigrid::detail {
using OctFace = int;
enum : int { XL, XU, YL, YU, ZL, ZU, OCT_NSIB };
constexpr OctFace invert(OctFace face) { return face ^ 1; }
}

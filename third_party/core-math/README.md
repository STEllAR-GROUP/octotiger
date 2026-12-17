# CORE-MATH binary64 asinh

[Upstream source](https://github.com/lntue/core-math/blob/fde815f8390147372c0acde41942eafdf704580d/src/binary64/asinh/asinh.c)
from [CORE-MATH](https://core-math.gitlabpages.inria.fr/), Git blob
`f08c33a4c2af8c13467465956fc540d93671af14`. Only trailing whitespace
was stripped. The MIT license and copyright notice are in the source.

The CPU white-dwarf equation of state needs reproducible rounding under
cancellation. CMake renames the entry point to `octotiger_wd_asinh`
and compiles it as C with contraction disabled. The explicit fused
operations in the algorithm must remain fused.

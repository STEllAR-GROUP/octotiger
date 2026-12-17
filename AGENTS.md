# Repository instructions

## GPU placement for HPX runs

On every GPU system, launch one HPX process (locality) per allocated
GPU on each node. Bind each process to its own GPU and pin its workers
to a disjoint set of physical cores. Use one socket per process when
the GPU and socket counts match. With more GPUs than sockets, divide
each socket's cores among its processes. Within these constraints,
choose the closest GPU by NUMA affinity. Some nodes attach both GPUs
to the same socket. Keep the two CPU sockets in use and record the
remote GPU access. Respect the scheduler's CPU and GPU masks. Check
process affinity and physical GPU assignments before collecting timings.

On a Queen Bee gpu2 node, use two localities with 32 cores on each
locality's socket and one A100 each. On a six-GPU node such as Summit,
use six localities per node. Reserve whole Queen Bee nodes for runs,
including tests and benchmarks. Builds and post-processing may use
partial nodes.

## Unsupported angular momentum correction variables

Treat the gas angular momentum correction variables `lx`, `ly`, and `lz` and
the radiation angular momentum correction variables `wx`, `wy`, and `wz`
as unsupported wherever they exist. Ignore them in implementations, reviews,
tests, and comparisons.

The only exception is SILO input. Recognize these names solely to skip the
fields when present. Do not read their values or require the fields to exist.

## Regression reference files

When a bug fix or algorithm change requires updating a reference file,
document which file changed, why the previous result was wrong or is no
longer expected, and which fix or algorithm change caused the difference.

Demonstrate the cause with a before-and-after test. Run the same case with
the same inputs, settings, and comparison criteria before and after the
change. Record both revisions, the commands, and the observed differences
against the original reference. Explain why the new result is correct and
verify that the updated reference passes. Include this evidence with the
reference change.

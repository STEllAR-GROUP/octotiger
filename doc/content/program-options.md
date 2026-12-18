# Program Options

## Gravity at coarse–fine boundaries

At a coarse–fine AMR boundary, pairs that fail the multipole acceptance
criterion use the actual eight fine-cell masses and their centers. The
coarse cell and the fine cells receive opposite, central pair forces.
These direct interactions need no angular momentum correction. Accepted
far interactions retain the multipole expansion and its optional correction.
This applies to both density and density-derivative gravity solves.

The extra boundary masses are packed into existing upward, neighbor, and
downward messages, without adding message exchanges. Cell indices and
positions are implicit in cached mesh geometry. Only masses needed by the
opened pairs are transmitted.

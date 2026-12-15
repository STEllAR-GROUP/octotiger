# Repository instructions

## Unsupported angular momentum correction variables

Treat the gas angular momentum correction variables `lx`, `ly`, and `lz` and
the radiation angular momentum correction variables `wx`, `wy`, and `wz`
as unsupported wherever they exist. Ignore them in implementations, reviews,
tests, and comparisons.

The only exception is SILO input. Recognize these names solely to skip the
fields when present. Do not read their values or require the fields to exist.

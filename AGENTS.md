# Repository instructions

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

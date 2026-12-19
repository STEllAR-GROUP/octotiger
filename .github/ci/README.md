# CPU regression tests

Pull requests targeting `master` run the `CPU regression suite (PR)` check on
GitHub-hosted Ubuntu. The job builds the proposed merge with GCC 13 and HPX 2.0.0,
then runs the full CPU CTest suite against the pinned `octotiger-testdata` submodule.
The CPU job runs the suite once and shows the passed and total counts in its
Actions summary. After it finishes, each reported case appears in the pull
request's checks list as `CTest / <test name>`. The PR-list badge counts those
cases along with the CPU job and other checks such as Codacy. Open a case's
Details link for the run that produced the result.

The CPU workflow uploads a compact report of names and outcomes. A separate
`workflow_run` workflow on `master` publishes the results on the tested PR
commit, including for fork PRs. A build that stops before CTest produces no
per-case results. Skipped and disabled cases are labeled as skipped and count
as successful commit statuses in GitHub's badge.

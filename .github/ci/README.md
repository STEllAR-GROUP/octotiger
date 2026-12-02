# CPU regression tests

Pull requests targeting `master` run the `CPU regression suite (PR)` check on
GitHub-hosted Ubuntu. The job builds the proposed merge with GCC 13 and HPX 2.0.0,
then runs the full CPU CTest suite against the pinned `octotiger-testdata` submodule.
The Actions run summary shows how many tests passed out of the total.
Open the check on the pull request to see the build log and any failing tests.

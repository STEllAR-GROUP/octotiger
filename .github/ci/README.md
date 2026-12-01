# CPU and CUDA testing

Pull requests targeting `master` run the CPU regression suite on GitHub-hosted Ubuntu.
The `CPU regression suite (PR)` check tests the proposed merge with `master`.

Every push to `digitalocean_cuda_ci` also runs the CPU suite.
To run the CUDA Sod regression on that push, include `[run cuda]` in the **last commit message**
in the push. A push containing ten commits tests the tip once.

To request CUDA for the current source without changing any files, run the following
commands on `digitalocean_cuda_ci`.

```sh
git commit --allow-empty -m "Run GPU regression [run cuda]"
git push origin digitalocean_cuda_ci
```

Open **Actions → Octo-Tiger tests** for build logs and CTest results. GPU requests run one
at a time. Each request creates one DigitalOcean RTX 4000 Ada in Toronto, builds the pushed
revision on it, and runs the device-only CUDA hydrodynamics regression and its numerical
checks. DigitalOcean bills from Droplet creation to destruction, including build time.

For an explicitly approved H100 verification, a repository admin can set the `gpu-ci`
environment variable `H100_VERIFICATION_SHA` to the full commit SHA before pushing that
commit. Only its first run attempt uses one New York (NYC2) H100. Remove the variable once the
request has started. The build reads the compute capability from the allocated GPU.

The GitHub environment `gpu-ci` is restricted to `digitalocean_cuda_ci`. Store the scoped
DigitalOcean token as its `DIGITALOCEAN_ACCESS_TOKEN` secret. The token requires create,
read and delete access for Droplets and SSH keys, plus DigitalOcean's required read scopes.
Only the GitHub-hosted provisioning and cleanup steps receive this token.

The GPU job removes its Droplet and temporary SSH key on exit. A second GitHub-hosted job
checks for leftovers. If both jobs are interrupted, look for the exact
`octotiger-cuda-<repository-id>-<run-id>-<attempt>` name in the DigitalOcean dashboard.
Destroy that Droplet to stop billing and remove the matching temporary SSH key.

#!/usr/bin/env bash
# Build Octo-Tiger and run its CPU suite or native CUDA Sod regression on Ubuntu 24.04.
# Distributed under the Boost Software License, Version 1.0.
set -euo pipefail

if [[ $# != 1 || ( $1 != cpu && $1 != cuda ) ]]; then
    echo "Usage: $0 cpu|cuda" >&2
    exit 2
fi
backend=$1
repo_root=$(cd "$(dirname "$0")/../.." && pwd)
prefix="${HOME}/.cache/octotiger-ci/${backend}"
work_dir=$(mktemp -d "${RUNNER_TEMP:-/tmp}/octotiger-build.XXXXXXXX")
export HPX_USE_GUARD_PAGES=0
export CC=/usr/bin/gcc-13 CXX=/usr/bin/g++-13
# Use half the available vCPUs for the memory-intensive C++ and CUDA compilations.
export CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-$((($(nproc) + 1) / 2))}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

sudo apt-get -o DPkg::Lock::Timeout=120 update -qq
sudo env DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=120 install -y \
    --no-install-recommends build-essential gcc-13 g++-13 cmake ninja-build curl git \
    vc-dev libasio-dev libhwloc-dev libboost-filesystem-dev libboost-program-options-dev \
    libhdf5-dev zlib1g-dev python3-numpy

cd "$repo_root"
git submodule update --init --depth=1 -- octotiger-testdata
cuda=OFF
cuda_args=()
if [[ $backend == cuda ]]; then
    cuda=ON
    # HPX 2.0's stdexec headers fail in the CUDA 13.1 host pass with GCC 13.
    sudo env DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=120 install -y \
        --no-install-recommends cuda-nvcc-12-8 libcublas-dev-12-8
    cuda_root=/usr/local/cuda-12.8
    export CUDACXX="$cuda_root/bin/nvcc"
    export PATH="$cuda_root/bin:$PATH"
    export LD_LIBRARY_PATH="$cuda_root/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    nvidia-smi -L
    nvcc --version
    cuda_capability=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader)
    cuda_args=("-DCMAKE_CUDA_ARCHITECTURES=${cuda_capability/./}" -DCMAKE_CUDA_STANDARD=20
               "-DCMAKE_CUDA_HOST_COMPILER=$CXX" "-DCUDAToolkit_ROOT=$cuda_root")
fi

# Use Ubuntu's matching cmake/ctest on both runners, including when Actions
# prepends a newer Kitware release to PATH.
configure() {
    /usr/bin/cmake -S "$1" -B "$2" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        "-DCMAKE_INSTALL_PREFIX=$prefix" "-DCMAKE_PREFIX_PATH=$prefix" "${@:3}"
}

fetch_source() {
    local repository=$1 revision=$2 destination=$3
    mkdir -p "$destination"
    curl --fail --silent --show-error --location --retry 3 \
        "https://codeload.github.com/$repository/tar.gz/$revision" |
        tar -xz --strip-components=1 -C "$destination"
}

export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ ! -f $prefix/installed ]]; then
    # Silo 4.12 supplies the browser's --proper-exit-code regression checks.
    fetch_source LLNL/Silo 3285c796318ac7ffc442ec5593abb1159b59e753 "$work_dir/silo"
    configure "$work_dir/silo" "$work_dir/silo-build" -DSILO_ENABLE_FORTRAN=OFF \
        -DSILO_ENABLE_SILOCK=OFF -DSILO_ENABLE_ZFP=OFF -DSILO_ENABLE_BROWSER=ON
    /usr/bin/cmake --build "$work_dir/silo-build" --target install

    # Official HPX v2.0.0, including its pinned stdexec dependency.
    fetch_source TheHPXProject/hpx c8a2b59c1100ac975222927b2a85192f406e1ba2 "$work_dir/hpx"
    configure "$work_dir/hpx" "$work_dir/hpx-build" -DHPX_WITH_CXX_STANDARD=20 \
        -DHPX_WITH_MALLOC=system -DHPX_WITH_TESTS=OFF -DHPX_WITH_EXAMPLES=OFF \
        "-DHPX_WITH_CUDA=$cuda" "${cuda_args[@]}"
    /usr/bin/cmake --build "$work_dir/hpx-build" --target install

    # CPPuddle v0.4.0 still names the pre-HPX-2 promise header and posting API.
    fetch_source SC-SGS/CPPuddle 5d189e5b910d03901b358ffa5c2539e2e71edb06 "$work_dir/cppuddle"
    sed -i -e 's@<hpx/lcos/promise.hpp>@<hpx/modules/futures.hpp>@' \
           -e 's/hpx::apply(exec,/hpx::post(exec,/' \
        "$work_dir/cppuddle/include/cppuddle/kernel_aggregation/detail/aggregation_executors_and_allocators.hpp"
    configure "$work_dir/cppuddle" "$work_dir/cppuddle-build" -DCPPUDDLE_WITH_HPX=ON \
        "${cuda_args[@]}"
    /usr/bin/cmake --build "$work_dir/cppuddle-build" --target install
    touch "$prefix/installed"
fi

configure "$repo_root" "$work_dir/build" -DOCTOTIGER_WITH_TESTS=ON \
    -DOCTOTIGER_WITH_CXX20=ON -DCMAKE_POLICY_DEFAULT_CMP0119=NEW \
    -DCMAKE_CXX_FLAGS=-march=native -DPython3_EXECUTABLE=/usr/bin/python3 \
    "-DOCTOTIGER_WITH_CUDA=$cuda" "${cuda_args[@]}"
test_args=(--test-dir "$work_dir/build" --parallel 1 --output-on-failure --no-tests=error)
if [[ $backend == cuda ]]; then
    /usr/bin/cmake --build "$work_dir/build" --target octotiger
    /usr/bin/ctest "${test_args[@]}" -R '^test_problems[.]gpu[.]sod_cuda([.]|$)'
else
    /usr/bin/cmake --build "$work_dir/build"
    /usr/bin/ctest "${test_args[@]}"
fi

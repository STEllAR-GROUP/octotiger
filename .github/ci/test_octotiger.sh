#!/usr/bin/env bash
# Build Octo-Tiger and run its CPU regression suite on Ubuntu.
# Distributed under the Boost Software License, Version 1.0.
set -euo pipefail

repo_root=$(cd "$(dirname "$0")/../.." && pwd)
prefix="${HOME}/.cache/octotiger-ci/cpu"
work_dir=$(mktemp -d "${RUNNER_TEMP:-/tmp}/octotiger-build.XXXXXXXX")
export HPX_USE_GUARD_PAGES=0
export CC=/usr/bin/gcc-13 CXX=/usr/bin/g++-13
# Use half the available vCPUs for the memory-intensive C++ compilations.
export CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-$((($(nproc) + 1) / 2))}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

sudo apt-get -o DPkg::Lock::Timeout=120 update -qq
sudo env DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=120 install -y \
    --no-install-recommends build-essential gcc-13 g++-13 cmake ninja-build curl git \
    vc-dev libasio-dev libhwloc-dev libboost-filesystem-dev libboost-program-options-dev \
    libhdf5-dev zlib1g-dev python3-numpy

cd "$repo_root"
git submodule update --init --depth=1 -- octotiger-testdata

# Use Ubuntu's matching cmake and ctest even when Actions prepends another release to PATH.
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
        -DHPX_WITH_MALLOC=system -DHPX_WITH_TESTS=OFF -DHPX_WITH_EXAMPLES=OFF
    /usr/bin/cmake --build "$work_dir/hpx-build" --target install

    # CPPuddle v0.4.0 still names the pre-HPX-2 promise header and posting API.
    fetch_source SC-SGS/CPPuddle 5d189e5b910d03901b358ffa5c2539e2e71edb06 "$work_dir/cppuddle"
    sed -i -e 's@<hpx/lcos/promise.hpp>@<hpx/modules/futures.hpp>@' \
           -e 's/hpx::apply(exec,/hpx::post(exec,/' \
        "$work_dir/cppuddle/include/cppuddle/kernel_aggregation/detail/aggregation_executors_and_allocators.hpp"
    configure "$work_dir/cppuddle" "$work_dir/cppuddle-build" -DCPPUDDLE_WITH_HPX=ON
    /usr/bin/cmake --build "$work_dir/cppuddle-build" --target install
    touch "$prefix/installed"
fi

configure "$repo_root" "$work_dir/build" -DOCTOTIGER_WITH_TESTS=ON \
    -DOCTOTIGER_WITH_CXX20=ON -DCMAKE_POLICY_DEFAULT_CMP0119=NEW \
    -DCMAKE_CXX_FLAGS=-march=native -DPython3_EXECUTABLE=/usr/bin/python3
/usr/bin/cmake --build "$work_dir/build"
report="$work_dir/ctest.xml"
ctest_status=0
/usr/bin/ctest --test-dir "$work_dir/build" --parallel 1 --output-on-failure --no-tests=error \
    --output-junit "$report" || ctest_status=$?

if [[ -n ${GITHUB_STEP_SUMMARY:-} && -f $report ]]; then
    report_status=0
    python3 - "$report" >> "$GITHUB_STEP_SUMMARY" <<'PYTHON' || report_status=$?
import json
import os
import sys
import xml.etree.ElementTree as ET

with open(sys.argv[1], "rb") as report:
    elements = ET.iterparse(report, events=("start", "end"))
    _, suite = next(elements)
    total = int(suite.attrib["tests"])
    failed = int(suite.attrib["failures"])
    skipped = int(suite.attrib["skipped"])
    disabled = int(suite.attrib["disabled"])
    passed = total - failed - skipped - disabled

    print(f"### CPU regression tests\n\n**{passed} passed / {total} total**")
    print(f"\n{failed} failed, {skipped} skipped, {disabled} disabled.")

    if os.environ.get("RUNNER_TEMP") and os.environ.get("GITHUB_OUTPUT"):
        cases = {}
        for event, case in elements:
            if event != "end" or case.tag != "testcase":
                continue
            status = case.get("status")
            skipped_case = case.find("skipped")
            # CTest also emits <skipped> for missing executables and failed prerequisites.
            if case.find("failure") is not None or case.find("error") is not None:
                result = "failure"
            elif status == "run":
                result = "success"
            elif status == "disabled" or (
                status == "notrun" and skipped_case is not None
                and skipped_case.get("message", "").startswith("SKIP_")
            ):
                result = "skipped"
            else:
                result = "failure"
            cases[case.attrib["name"]] = result
            suite.clear()

        if len(cases) != total:
            sys.exit("CTest report must contain a distinct name for every case")
        with open(os.path.join(os.environ["RUNNER_TEMP"], "ctest-cases.json"), "w") as output:
            json.dump(cases, output, separators=(",", ":"))
        with open(os.environ["GITHUB_OUTPUT"], "a") as outputs:
            print("cases_ready=true", file=outputs)
PYTHON
    if (( ctest_status == 0 )); then
        ctest_status=$report_status
    fi
fi
exit "$ctest_status"

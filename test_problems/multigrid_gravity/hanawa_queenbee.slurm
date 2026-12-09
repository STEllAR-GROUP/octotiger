#!/bin/bash
#SBATCH --job-name=hanawa-poisson
#SBATCH --account=loni_graphshpx
#SBATCH --partition=gpu2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --gres-flags=enforce-binding
#SBATCH --time=00:10:00
#SBATCH --output=hanawa-%j.log

# Submit from the checkout or the extracted H&M benchmark sources.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source "${OCTOTIGER_QB_ENV:-/work/dmarce1/octotiger-fmm-a100-g1OfZqLy/environment.sh}"
export OMP_NUM_THREADS=1 CUDA_DISABLE_PTX_JIT=1
out="$PWD/results-$SLURM_JOB_ID"
mkdir "$out"
root="$PWD"
mg=src/multigrid_gravity/multigrid
flags=(-std=c++17 -O3 -DNDEBUG -DOCTOTIGER_MG_BENCHMARK -DOCTOTIGER_MG_CUDA -DOCTOTIGER_GRIDDIM=8 -I"$root")
g++ "${flags[@]}" -march=native -fopenmp-simd -c "$mg/hanawa_kernel.cpp" -o "$out/cpu.o"
g++ "${flags[@]}" -c test_problems/multigrid_gravity/hanawa_bench.cpp -o "$out/bench.o"
nvcc "${flags[@]}" -ccbin "$(command -v g++)" -arch=sm_80 -c "$mg/hanawa_cuda.cu" -o "$out/gpu.o"
nvcc -ccbin "$(command -v g++)" -arch=sm_80 "$out"/{bench,cpu,gpu}.o -o "$out/bench"
cuobjdump -arch sm_80 --dump-resource-usage "$out/bench" > "$out/sm80.txt"
{
    hostname
    g++ --version
    nvcc --version
    lscpu
    nvidia-smi --query-gpu=name,pci.bus_id,memory.total,driver_version --format=csv
    sha256sum "$out/bench" "$mg"/hanawa_{cuda.cu,cuda_pencils.cuh,kernel.cpp,kernel.hpp,stencil.hpp} \
        src/multigrid_gravity/real.h test_problems/multigrid_gravity/hanawa_bench.cpp
} > "$out/environment.txt"

srun -N1 -n1 -c "$SLURM_CPUS_PER_TASK" --cpu-bind=cores python3 - "$out" <<'PY'
import ctypes
import os
from pathlib import Path
import subprocess
import sys

out = Path(sys.argv[1])
bus = ctypes.create_string_buffer(32)
status = ctypes.CDLL("libcudart.so").cudaDeviceGetPCIBusId(bus, len(bus), 0)
if status:
    raise RuntimeError(f"CUDA device lookup failed with status {status}")
device = bus.value.decode().lower()
model = subprocess.check_output(["nvidia-smi", "-i", device, "--query-gpu=name", "--format=csv,noheader"],
                                universal_newlines=True).strip()
if "A100" not in model:
    raise RuntimeError(f"Expected A100, received {model}")
node = int(Path(f"/sys/bus/pci/devices/{device}/numa_node").read_text())
allowed = sorted(os.sched_getaffinity(0))
local = [i for i in allowed if Path(f"/sys/devices/system/cpu/cpu{i}/node{node}").exists()]
cpu = (local or allowed)[0]
os.sched_setaffinity(0, {cpu})
with (out / "environment.txt").open("a") as info:
    print(f"Device {model} at {device}, GPU NUMA node {node}, CPUs {allowed}, pinned CPU {cpu}", file=info)
subprocess.run([str(out / "bench"), "cuda", "129", "check"], check=True)
for blocks in (1, 4, 16, 64, 512, 2048):
    with (out / f"cuda-{blocks}.csv").open("w") as output:
        subprocess.run([str(out / "bench"), "cuda", str(blocks), "16", "25"], stdout=output, check=True)
PY

#!/bin/bash
#SBATCH --job-name=ppm4-a100
#SBATCH --account=loni_graphshpx
#SBATCH --partition=gpu2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:12:00
#SBATCH --output=ppm4-%j.log

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source /work/dmarce1/octotiger-fmm-a100-g1OfZqLy/environment.sh
set -u
export CUDA_DISABLE_PTX_JIT=1 OMP_NUM_THREADS=1
out="results-${SLURM_JOB_ID}"
mkdir "$out"
hostname > "$out/node.txt"
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total,clocks.max.sm --format=csv > "$out/gpu.txt"
nvcc --version > "$out/compiler.txt"
"$CXX" --version >> "$out/compiler.txt"
cmake --version >> "$out/compiler.txt"
cmake -S tools/ppm4_benchmark -B "$out/build" -DCMAKE_BUILD_TYPE=Release \
  -DPPM4_BENCH_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_CXX_COMPILER="$CXX" \
  -DCMAKE_CUDA_HOST_COMPILER="$CXX" -DCMAKE_CUDA_COMPILER="$(command -v nvcc)"
cmake --build "$out/build" -j "${SLURM_CPUS_PER_TASK}"
exe="$out/build/ppm4_benchmark"
cuobjdump --gpu-architecture sm_80 --dump-resource-usage "$exe" > "$out/sm80-resources.txt"
sha256sum "$exe" > "$out/binary.sha256"
for batch in 1 8 32 64; do
  srun -N1 -n1 -c "${SLURM_CPUS_PER_TASK}" --cpu-bind=cores "$exe" \
    --backend cuda --batch "$batch" --samples 16 --warmup 3 --repeats 3 > "$out/batch-$batch.csv"
done

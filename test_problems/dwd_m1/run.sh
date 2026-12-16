#!/usr/bin/env bash
# Usage: run.sh /path/to/octotiger NEW_DIRECTORY [checkpoint.silo [steps]]
set -euo pipefail
if (( $# < 2 || $# > 4 )); then
    echo "Usage: $0 /path/to/octotiger NEW_DIRECTORY [checkpoint.silo [steps]]" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
exe=$(realpath -e "$1")
steps=${4:-50}
if [[ ! -x "$exe" || ! "$steps" =~ ^[1-9][0-9]*$ ]] || (( steps < 2 )); then
    echo "Supply an executable and at least two steps." >&2
    exit 2
fi
seed=
if [[ -n ${3:-} ]]; then
    seed=$(realpath -e "$3")
fi
mkdir -- "$2"
cd -- "$2"
common=(stdbuf -oL -eL "$exe" "--hpx:threads=${HPX_NUM_WORKER_THREADS:-8}" --hpx:bind=none
    "--config_file=$here/dwd.ini")
if [[ -z "$seed" ]]; then
    cp "$here/scf.init" .
    # The fresh SCF path exits after one batch. Save the post-SCF state
    # first, then evolve from that same state for any requested duration.
    "${common[@]}" --output=initial --atomic_mass 12 12 12 12 12 \
        --atomic_number 6 6 6 6 6 --X 0 0 0 0 0 --Z 1 1 1 1 1 2>&1 | tee scf.log
    seed="$PWD/initial.silo"
fi
# Control for isolating tracer heating from total-energy synchronization.
if [[ ${DWD_TRACER_ONLY:-0} == 1 ]]; then
    common+=(--dual_energy_sw1=1 --dual_energy_sw2=1)
fi
if [[ -n ${DWD_HARD_DT:-} ]]; then
    common+=("--hard_dt=$DWD_HARD_DT")
fi
"${common[@]}" "--restart_filename=$seed" "--stop_step=$((steps-1))" 2>&1 | tee run.log
test -s final.silo
awk -v last="$((steps-1))" 'END {exit !(NR && $1 == last)}' step.dat

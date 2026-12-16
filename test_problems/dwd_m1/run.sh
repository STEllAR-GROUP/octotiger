#!/usr/bin/env bash
# Usage: run.sh /path/to/octotiger NEW_DIRECTORY [checkpoint.silo [steps]]
set -euo pipefail
if [[ ${1:-} == --level4-cohe ]]; then
    shift
    scf=scf-cohe.init
    default_steps=100
    mesh=(--max_level=4)
    DWD_HARD_DT=${DWD_HARD_DT:-0.00025}
    # A_bar = 1/(0.5/12 + 0.5/16), Q_bar = A_bar/2 for a 50/50 C/O core.
    # Slots are primary core, primary He, donor core, donor He, He filler.
    composition=(--atomic_mass 13.714285714285714 4 13.714285714285714 4 4
        --atomic_number 6.857142857142857 2 6.857142857142857 2 2
        --X 0 0 0 0 0 --Z 1 0 1 0 0)
else
    scf=scf.init
    default_steps=50
    mesh=()
    composition=(--atomic_mass 12 12 12 12 12 --atomic_number 6 6 6 6 6
        --X 0 0 0 0 0 --Z 1 1 1 1 1)
fi
if (( $# < 2 || $# > 4 )); then
    echo "Usage: $0 /path/to/octotiger NEW_DIRECTORY [checkpoint.silo [steps]]" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
exe=$(realpath -e "$1")
steps=${4:-$default_steps}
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
    "--config_file=$here/dwd.ini" "${mesh[@]}")
if [[ -z "$seed" ]]; then
    cp "$here/$scf" scf.init
    # The fresh SCF path exits after one batch. Save the post-SCF state
    # first, then evolve from that same state for any requested duration.
    "${common[@]}" --output=initial "${composition[@]}" 2>&1 | tee scf.log
    seed="$PWD/initial.silo"
fi
# Control for isolating tracer heating from total-energy synchronization.
if [[ ${DWD_TRACER_ONLY:-0} == 1 ]]; then
    common+=(--dual_energy_sw1=1 --dual_energy_sw2=1)
fi
if [[ -n ${DWD_RAD_KERNEL:-} ]]; then
    common+=("--rad_kernel=$DWD_RAD_KERNEL")
fi
if [[ -n ${DWD_RAD_CFL:-} ]]; then
    common+=("--rad_cfl=$DWD_RAD_CFL")
fi
if [[ -n ${DWD_RAD_PD_ARS:-} ]]; then
    common+=("--rad_pd_ars=$DWD_RAD_PD_ARS")
fi
if [[ -n ${DWD_HARD_DT:-} ]]; then
    common+=("--hard_dt=$DWD_HARD_DT")
fi
"${common[@]}" "--restart_filename=$seed" "--stop_step=$((steps-1))" 2>&1 | tee run.log
test -s final.silo
awk -v last="$((steps-1))" 'END {exit !(NR && $1 == last)}' step.dat

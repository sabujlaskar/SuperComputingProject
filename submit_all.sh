#!/bin/bash
# Submit one Slurm job per experiment (and per resources.py run); each job gets its own A100.
#
#   ./submit_all.sh fa2     exp01-04 and 08-10 (venv_fa2), exp07 (venv_fa2), resources.py,
#                           exp05-06 and resources.py --tiles (venv_fa2_tiles)
#   ./submit_all.sh fa1     exp01-04 and 08-10 (venv_fa1), resources.py
#
# Run it from the folder that holds measure.py and the venvs. A job that hits its time limit
# can simply be submitted again: finished pairs / configurations are skipped.
# The time limits are estimates; resources.py (Nsight Compute) has the least certain ones.
set -euo pipefail
FLASH=${1:?usage: ./submit_all.sh fa1|fa2}
mkdir -p logs results

submit() {  # job-name  venv  time-limit  script [options...]
    local name=$1 venv=$2 limit=$3
    shift 3
    sbatch --parsable --job-name="$name" --time="$limit" run_experiment.slurm "$FLASH" "$venv" "$@"
}
exp() {  # script  venv  time-limit
    submit "${1%.py}_$FLASH" "$2" "$3" "$1" --flash "$FLASH"
}

V=venv_$FLASH
exp exp01_seqlen_batch.py "$V" 04:00:00
exp exp02_heads.py        "$V" 01:30:00
exp exp03_dim.py          "$V" 01:00:00
exp exp04_models.py       "$V" 05:00:00
exp exp08_precision.py    "$V" 02:00:00
exp exp09_causal_mask.py  "$V" 02:00:00
exp exp10_phases.py       "$V" 03:00:00
submit "resources_$FLASH" "$V" "$([ "$FLASH" = fa2 ] && echo 12:00:00 || echo 06:00:00)" \
    resources.py --flash "$FLASH"

if [ "$FLASH" = fa2 ]; then
    exp exp05_tiles.py      venv_fa2_tiles 06:00:00
    exp exp06_smem_modes.py venv_fa2_tiles 05:00:00
    exp exp07_split_kv.py   "$V"           08:00:00
    submit resources_fa2_tiles venv_fa2_tiles 08:00:00 resources.py --flash fa2 --tiles
fi

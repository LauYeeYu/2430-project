#!/bin/bash
# Trainer-only replay runs (run_base_gsm8k.sh replay mode: no SGLang, every step trains on one saved batch), one after
# another on one 2-node allocation. Each variant is name[@model][#recipe args]=<extra Miles/Megatron train args>, where
# model is a REPLAY_MODELS subdirectory or an absolute model dir (containing Moonlight-16B-A3B_torch_dist), and recipe
# args go to run_moonlight_16b_a3b_gsm8k_colocate.py (e.g. 'ema@ep3#--expert-reloc ema=--log-probs-backend fused').
#   sbatch -p <cpu-partition> -c 2 --mem=8G -t 02:00:00 -o <log> run_replay_set.sh \
#       <alloc-id> <replay-data-dir> 'def@ep3=<train args>' 'ema@ep3#--expert-reloc ema=<train args>'
# Env: MODEL_DIR (default model for variants without @), REPLAY_MODELS (default RUNS_DIR/replay-models),
#      REPLAY_STEPS (default 3), REPLAY_PROFILE (default 1), RUN_PREFIX (default moonlight-16b-a3b-gsm8k-colocate-replay-).
# Runs land in RUNS_DIR/<RUN_PREFIX><name>; an existing run dir is skipped.
set -uo pipefail
# Slurm runs a copy of a batch script: find this directory from the submitted path, then load config.sh.
if [ -z "${RECIPE_DIR:-}" ]; then
    RECIPE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
    if [ ! -f "$RECIPE_DIR/config.sh" ]; then
        RECIPE_DIR=$(dirname "$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')")
    fi
fi
source "$RECIPE_DIR/config.sh"
ALLOC=$1; DATA=$2; shift 2
Y=$RUNS_DIR
RC=$RECIPE_DIR
PM=${REPLAY_MODELS:-$RUNS_DIR/replay-models}
MD=${MODEL_DIR:-}
test -f "$DATA/batch.pt" || { echo "$DATA has no batch.pt (make_replay_data.py)"; exit 1; }
for variant in "$@"; do
    name=${variant%%=*}; extra=${variant#*=}
    recipe_extra=""
    if [[ $name == *#* ]]; then recipe_extra=${name#*#}; name=${name%%#*}; fi
    MD=${MODEL_DIR:-}
    # name@<model-dir-or-placement-name>: train from another converted model, e.g. 'ls-fused@ls=...'
    if [[ $name == *@* ]]; then
        MD=${name#*@}; name=${name%%@*}
        [[ $MD == /* ]] || MD=$PM/$MD
    fi
    test -n "$MD" || { echo "$name: no model (name@model or MODEL_DIR)"; exit 1; }
    test -f "$MD/Moonlight-16B-A3B_torch_dist/latest_checkpointed_iteration.txt" || { echo "$MD not converted"; exit 1; }
    RUN=$Y/${RUN_PREFIX:-moonlight-16b-a3b-gsm8k-colocate-replay-}$name
    if [ -e "$RUN" ]; then echo "skip $name: $RUN exists"; continue; fi
    if [ "$(sacct -X -n -j "$ALLOC" -o State | tr -d ' ')" != RUNNING ]; then echo "allocation $ALLOC not running"; exit 1; fi
    mkdir -p "$RUN/logs"
    printf '{"returncode": 0, "stop_reason": null, "note": "prepared"}\n' > "$RUN/logs/download.status.json"
    echo "$(date -Is) start $name ($extra) [$recipe_extra] from $MD"
    SUPERVISOR_JOB=1 REPLAY_DATA=$DATA EXTRA_ARGS="--model-dir $MD $recipe_extra" TRAIN_EXTRA="$extra" \
        bash "$RC/run_base_gsm8k.sh" "$ALLOC" replay "$RUN" 1 > "$RUN/logs/pipeline-supervisor.log" 2>&1
    rc=$?
    echo "$(date -Is) end $name rc=$rc $(grep -c perf/train_time "$RUN/logs/train.log" 2>/dev/null) steps logged"
    if [ "$rc" != 0 ]; then echo "$name failed; see $RUN/logs/train.log"; failed=1; fi
done
exit "${failed:-0}"

#!/bin/bash
# The end-to-end relocation experiment: two EPOCHS-epoch GRPO runs (default 3), one after the other on one 2-node
# allocation, identical except that the second relocates experts online (--expert-reloc ema). Both use the resident
# trainer, fused log-probs, a single forward per step and no KL metric. One checkpoint at a time: the first run's
# checkpoint is deleted before the second starts unless KEEP_CHECKPOINTS=1 (each is ~180-210 GB).
#   alloc=$(sbatch --parsable -p "$GPU_PARTITION" -t 06:00:00 -o "$RUNS_DIR/allocation-%j.log" allocate-2nodes.sbatch)
#   sbatch -p "$CPU_PARTITION" -c 2 --mem=8G -t 06:30:00 --dependency=after:$alloc+3 \
#       -o "$RUNS_DIR/epochs-pair-%j.log" run_epochs_pair.sh $alloc
# Env: NAME (default epochs-reloc; runs are RUNS_DIR/moonlight-16b-a3b-gsm8k-colocate-NAME-{default,reloc}),
#      EPOCHS (3), HOURS (3, cap per run), ARMS ("default reloc"; the run order), KEEP_CHECKPOINTS (0).
# More arms: sched adds the rollout scheduler (--rollout-scheduler ours), shadow adds it to reloc, e.g.
# ARMS="default shadow" for the default system against SHADOW.
# An existing run directory is skipped, so a resubmission continues with the missing arm.
set -uo pipefail
if [ -z "${RECIPE_DIR:-}" ]; then
    RECIPE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
    if [ ! -f "$RECIPE_DIR/config.sh" ]; then
        RECIPE_DIR=$(dirname "$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')")
    fi
fi
source "$RECIPE_DIR/config.sh"
A=${1:?usage: run_epochs_pair.sh <allocation-id>}
NAME=${NAME:-epochs-reloc}
F="--log-probs-backend fused --skip-actor-forward-only"
declare -A RECIPE_ARGS=([default]="--drop-kl-metric" [reloc]="--drop-kl-metric --expert-reloc ema"
    [sched]="--drop-kl-metric --rollout-scheduler ours"
    [shadow]="--drop-kl-metric --expert-reloc ema --rollout-scheduler ours")
previous=""
for arm in ${ARMS:-default reloc}; do
    RUN=$RUNS_DIR/moonlight-16b-a3b-gsm8k-colocate-$NAME-$arm
    if [ -n "$previous" ] && [ "${KEEP_CHECKPOINTS:-0}" != 1 ] && [ -d "$previous/checkpoints" ]; then
        echo "$(date -Is) deleting $previous/checkpoints ($(du -sh "$previous/checkpoints" | cut -f1))"
        rm -rf "$previous/checkpoints" && echo "$(date -Is) deleted"
    fi
    previous=$RUN
    if [ -e "$RUN" ]; then echo "skip $arm: $RUN exists"; continue; fi
    if [ "$(sacct -X -n -j "$A" -o State | tr -d ' ')" != RUNNING ]; then echo "allocation $A not running"; exit 1; fi
    mkdir -p "$RUN/logs"
    printf '{"returncode": 0, "stop_reason": null, "note": "prepared"}\n' > "$RUN/logs/download.status.json"
    echo "$(date -Is) start $arm [${RECIPE_ARGS[$arm]}] ($F) -> $RUN"
    SUPERVISOR_JOB=1 EPOCHS=${EPOCHS:-3} EXTRA_ARGS="${RECIPE_ARGS[$arm]}" TRAIN_EXTRA="$F" \
        bash "$RECIPE_DIR/run_base_gsm8k.sh" "$A" epochs "$RUN" "${HOURS:-3}" > "$RUN/logs/pipeline-supervisor.log" 2>&1
    rc=$?
    echo "$(date -Is) end $arm rc=$rc steps=$(grep -c perf/step_time "$RUN/logs/train.log" 2>/dev/null)" \
         "status=$(tr -d '\n ' < "$RUN/logs/train.status.json" 2>/dev/null)"
done
set -- ${ARMS:-default reloc}  # compare the first two arms
python3 "$RECIPE_DIR/compare_epochs.py" "$RUNS_DIR/moonlight-16b-a3b-gsm8k-colocate-$NAME-$1" \
    "$RUNS_DIR/moonlight-16b-a3b-gsm8k-colocate-$NAME-${2:-$1}" || true

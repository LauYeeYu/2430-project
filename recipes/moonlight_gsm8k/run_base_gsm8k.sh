#!/bin/bash
# Moonlight-16B-A3B (base) + GSM8K on two four-H100 nodes, colocated (train.py, --colocate). Port of
# recipes/qwen3_30b_a3b_gsm8k_colocate: same data (7424 GSM8K prompts), 256 prompts x 8 samples per step (29 steps per
# epoch), no evaluation; responses capped at 1024 tokens; GPU Adam. Layout:
#   trainer: TP4 x DP2, EP8 (expert DP1), GPU Adam, on all 8 GPUs
#   rollout: two SGLang engines of TP4 x EP4, one per node, on the same GPUs
#   memory:  trainer resident between steps, SGLang (0.42 of each GPU) frees its KV cache while training;
#            EXTRA_ARGS=--offload-trainer restores full offload of both sides (SGLang 0.7)
# Code: third_party/miles and third_party/sglang of EFFICIENT_RL (config.sh), bound into the image by container.sh.
# Modes:
#   smoke   3 steps, every rollout batch dumped, no checkpoints (bring-up check)
#   check   engines randomize their weights; verify the first update restores them bitwise, then exit
#   profile resume from an existing checkpoint (RESUME=1 with a checkpoints/ tracker, e.g. a symlinked iter dir)
#           for 3 steps of PROFILE_PROMPTS prompts (default 64) x 8, no saves; PyTorch-profiles the third step's
#           trainer (Miles --profile-target train_overall) into <output-dir>/profile. The smaller batch changes the
#           LR schedule's total, so the scheduler is reset from the arguments (LR is constant here).
#           Every rollout batch is saved to <output-dir>/rollout_data/<id>.pt for later replay runs.
#   replay  trainer only: no SGLang engines, no rollouts, no weight sync (Miles --load-debug-rollout-data). Every one
#           of REPLAY_STEPS steps (default 3) trains on the same saved batch REPLAY_DATA (a make_replay_data.py output
#           dir), starting from the model (--model-dir via EXTRA_ARGS); the last step is PyTorch-profiled into
#           <output-dir>/profile unless REPLAY_PROFILE=0. TRAIN_EXTRA works as in profile mode. Identical data in
#           every run, so A/B differences come from the change under test, not from different rollouts.
#   Profile and replay runs drop the zero-coefficient KL metric (no reference model); KL_METRIC=1 keeps it.
#   epochs  EPOCHS epochs (default 3) capped at HOURS (default 8), every rollout batch dumped, one checkpoint
#           at each epoch's last step (~210 GB; the previous one is deleted just before each save)
# AFTER_JOB=<allocation id> queues the supervisor to start once that allocation starts (sbatch --dependency=after).
# RECORD_ROUTING=1 records every training token's routed experts into rollout_data (smoke/epochs only; ~350 MB per
#          step as uint8 [tokens, 27, 6]) without routing replay, so training is unchanged.
# RESUME=1 reuses an existing output directory; the pipeline resumes from its latest checkpoint (--load), and
#          rollout_data/<id>.pt of the replayed steps are overwritten.
# Needs a two-node allocation (allocate-2nodes.sbatch) and the downloaded model; the first run converts the
# checkpoint to MODELS_DIR/<model>_torch_dist on one node (~10 min) unless it already exists.
# Paths and partitions: config.sh. Outputs: RUNS_DIR/moonlight-16b-a3b-gsm8k-colocate-<mode> unless output-dir is given.
# Run on a login node; it submits a small CPU supervisor job (login nodes kill a closed session's processes).
# Usage: bash run_base_gsm8k.sh <slurm-job-id> <mode> [output-dir] [hours]
set -euo pipefail
JOB_ID=${1:?Usage: $0 <slurm-job-id> <mode> [output-dir] [hours]}
MODE=${2:?Usage: $0 <slurm-job-id> <mode> [output-dir] [hours]}
# Slurm runs a copy of a batch script: find this directory from the submitted path, then load config.sh.
if [ -z "${RECIPE_DIR:-}" ]; then
    RECIPE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
    if [ ! -f "$RECIPE_DIR/config.sh" ]; then
        RECIPE_DIR=$(dirname "$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')")
    fi
fi
source "$RECIPE_DIR/config.sh"
RECIPE=$RECIPE_DIR
RUN=${3:-$RUNS_DIR/moonlight-16b-a3b-gsm8k-colocate-$MODE}
HOURS=${4:-8}
MODEL=Moonlight-16B-A3B
MODELS=$MODELS_DIR
TIME_LIMIT_HOURS=1
SUPERVISOR_MINUTES=110
case "$MODE" in
    smoke) MODE_ARGS=(--num-rollout 3 --save-rollout-data --save-interval 0) ;;
    check) MODE_ARGS=(--num-rollout 1 --check-weight-update-equal --exit-after-first-weight-update --save-interval 0) ;;
    profile) MODE_ARGS=(--num-rollout "${PROFILE_LAST_ROLLOUT:?set PROFILE_LAST_ROLLOUT to the checkpoint step + 3}"
        --save-interval 0 --rollout-batch-size "${PROFILE_PROMPTS:-64}" --keep-checkpoints 99 --save-rollout-data
        --extra-train-args "--override-opt-param-scheduler --use-pytorch-profiler --profile-step-start 2 --profile-step-end 3 --profile-target train_overall --tensorboard-dir $RUN/profile ${TRAIN_EXTRA:-}") ;;
    replay) REPLAY_DATA=${REPLAY_DATA:?set REPLAY_DATA to a make_replay_data.py output directory}
        REPLAY_STEPS=${REPLAY_STEPS:-3}
        REPLAY_PROMPTS=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["prompts"])' "$REPLAY_DATA/info.json")
        PROFILE_ARGS=""
        if [ "${REPLAY_PROFILE:-1}" = 1 ]; then
            PROFILE_ARGS="--use-pytorch-profiler --profile-step-start $((REPLAY_STEPS - 1)) --profile-step-end $REPLAY_STEPS --profile-target train_overall --tensorboard-dir $RUN/profile"
        fi
        MODE_ARGS=(--num-rollout "$REPLAY_STEPS" --save-interval 0 --rollout-batch-size "$REPLAY_PROMPTS" --keep-checkpoints 99
            --extra-train-args "--override-opt-param-scheduler --load-debug-rollout-data $RUN/replay_data/{rollout_id}.pt $PROFILE_ARGS ${TRAIN_EXTRA:-}") ;;
    epochs) MODE_ARGS=(--num-epochs "${EPOCHS:-3}" --save-rollout-data)
        TIME_LIMIT_HOURS=$HOURS
        SUPERVISOR_MINUTES=$(awk -v h="$HOURS" 'BEGIN { printf "%d", h * 60 + 60 }') ;;
    *) echo "Unknown mode $MODE" >&2; exit 1 ;;
esac
if [ "${RECORD_ROUTING:-0}" = 1 ]; then MODE_ARGS+=(--record-routing); fi
# TRAIN_EXTRA also reaches smoke/check/epochs runs (profile and replay put it into their own --extra-train-args).
if [[ $MODE != profile && $MODE != replay ]] && [ -n "${TRAIN_EXTRA:-}" ]; then MODE_ARGS+=(--extra-train-args "$TRAIN_EXTRA"); fi
# Profile and replay runs drop the zero-coefficient KL term (no reference model or ref log-prob pass; training math
# is unchanged, only the train/kl_loss metric goes away). KL_METRIC=1 keeps it.
if [[ $MODE == profile || $MODE == replay ]] && [ "${KL_METRIC:-0}" != 1 ]; then MODE_ARGS+=(--drop-kl-metric); fi
# TRAIN_EXTRA (profile mode): more Miles/Megatron train arguments appended to its --extra-train-args
#          (e.g. "--moe-token-dispatcher-type flex").
# EXTRA_ARGS: more recipe arguments, space-separated (e.g. "--model-dir <dir>" to train from another converted model).
if [ -n "${EXTRA_ARGS:-}" ]; then read -ra _EXTRA <<< "$EXTRA_ARGS"; MODE_ARGS+=("${_EXTRA[@]}"); fi
SCRIPT=$RECIPE/run_base_gsm8k.sh

if [ "${SUPERVISOR_JOB:-0}" != 1 ]; then
    SUPERVISOR_LOG=$RUN/logs/pipeline-supervisor.log
    if [ "${RESUME:-0}" = 1 ]; then
        if [ ! -f "$RUN/checkpoints/latest_checkpointed_iteration.txt" ]; then
            echo "RESUME=1 needs a checkpoint tracker in $RUN/checkpoints" >&2
            exit 1
        fi
        SUPERVISOR_LOG=$RUN/logs/pipeline-supervisor-resume-$(date +%Y%m%dT%H%M%S).log
    elif [ -e "$RUN" ]; then
        echo "Refusing to reuse existing output directory $RUN (set RESUME=1 to resume it)" >&2
        exit 1
    fi
    if ! ls "$MODELS/$MODEL"/*.safetensors >/dev/null 2>&1; then
        echo "Download $MODEL first: sbatch $RECIPE/download_model.sbatch" >&2
        exit 1
    fi
    mkdir -p "$RUN/logs"
    # The pipeline waits for a download marker; the weights and GSM8K data are already in place.
    printf '{"returncode": 0, "stop_reason": null, "note": "%s and GSM8K already prepared"}\n' "$MODEL" \
        > "$RUN/logs/download.status.json"
    SUPERVISOR=$(sbatch --parsable ${AFTER_JOB:+--dependency=after:$AFTER_JOB} \
        --job-name=supervise-moonlight-$MODE --partition="$CPU_PARTITION" "${SLURM_ACCOUNT_ARGS[@]}" \
        --cpus-per-task=2 --mem=8G --time=$SUPERVISOR_MINUTES --output="$SUPERVISOR_LOG" \
        --export=ALL,SUPERVISOR_JOB=1,RECORD_ROUTING=${RECORD_ROUTING:-0} "$SCRIPT" "$JOB_ID" "$MODE" "$RUN" "$HOURS")
    echo "Submitted supervisor job $SUPERVISOR for allocation $JOB_ID; logs in $RUN/logs"
    exit 0
fi

for name in $(env | grep -o '^SLURM_[A-Z0-9_]*'); do unset "$name"; done
# Record the exact code this run used (commits plus any local edits); container.sh binds these sources.
git -C "$EFFICIENT_RL" -c safe.directory="*" log --oneline -1 || true
git -C "$EFFICIENT_RL" -c safe.directory="*" status --short -- third_party/miles third_party/sglang || true
git -C "$REPO_DIR" -c safe.directory="*" log --oneline -1 || true
git -C "$REPO_DIR" -c safe.directory="*" status --short -- src recipes || true
if [ "$MODE" = replay ]; then
    # Rollout ids of a fresh start are 0..REPLAY_STEPS-1: point each at the one saved batch.
    mkdir -p "$RUN/replay_data"
    cp "$REPLAY_DATA/info.json" "$RUN/replay_data/info.json"
    for ((i = 0; i < REPLAY_STEPS; i++)); do ln -sfn "$REPLAY_DATA/batch.pt" "$RUN/replay_data/$i.pt"; done
fi
cd "$RUN"
exec python3 -u "$RECIPE/run_pipeline.py" \
    --job-id "$JOB_ID" --output-dir "$RUN" --model-name "$MODEL" \
    --run-id "gsm8k-moonlight-16b-a3b-colocate-$MODE" --time-limit-hours "$TIME_LIMIT_HOURS" \
    --stop-token-ids "163586 163585" \
    "${MODE_ARGS[@]}"

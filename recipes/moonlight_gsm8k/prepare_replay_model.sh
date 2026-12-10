#!/bin/bash
#SBATCH --job-name=prep-replay
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH --time=02:00:00
# Replay inputs from a finished epochs run: its latest checkpoint as an HF model with the original expert numbering
# (REPLAY_MODELS/<name>/Moonlight-16B-A3B), and one of its rollout batches as a replay batch
# (RUNS_DIR/replay-inputs/<name>-step<id>). If the run relocated experts, its checkpoint stores them in relocated
# slots: the placement in force at the save is read from expert_reloc/expert_reloc.jsonl and undone (expert tensors
# renamed only; the router is already in logical ids), and that placement is kept as placement.json so a replay can
# start from it (--expert-reloc-init). Then convert the model on a GPU node (convert_model_dirs.sbatch).
#   sbatch -p "$CPU_PARTITION" -o <log> prepare_replay_model.sh <run-dir> <name> [rollout-id (default: last)]
set -euo pipefail
if [ -z "${RECIPE_DIR:-}" ]; then
    RECIPE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
    if [ ! -f "$RECIPE_DIR/config.sh" ]; then
        RECIPE_DIR=$(dirname "$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')")
    fi
fi
source "$RECIPE_DIR/config.sh"
RUN=${1:?usage: prepare_replay_model.sh <run-dir> <name> [rollout-id]}; NAME=${2:?name}
OUT=${REPLAY_MODELS:-$RUNS_DIR/replay-models}/$NAME
ITER=$RUN/checkpoints/iter_$(printf %07d "$(cat "$RUN/checkpoints/latest_checkpointed_iteration.txt")")
ID=${3:-$(ls "$RUN/rollout_data" | sed -n 's/^\([0-9]*\)\.pt$/\1/p' | sort -n | tail -1)}
DATA=$RUNS_DIR/replay-inputs/$NAME-step$ID
run() { bash "$RECIPE_DIR/container.sh" python -u "$@"; }
mkdir -p "$OUT"
python3 "$RECIPE_DIR/reloc_placement_at.py" "$RUN" "$ITER" "$OUT"
if [ ! -f "$OUT/Moonlight-16B-A3B/model.safetensors.index.json" ]; then
    if [ -f "$OUT/logical_to_physical.json" ]; then
        rm -rf "$OUT/physical"
        run "$RECIPE_DIR/convert_ckpt_to_hf.py" "$ITER" "$OUT/physical" "$MODELS_DIR/Moonlight-16B-A3B"
        run "$RECIPE_DIR/permute_hf_experts.py" "$OUT/physical" "$OUT/logical_to_physical.json" \
            "$OUT/Moonlight-16B-A3B" --experts-only
        rm -rf "$OUT/physical"
    else
        run "$RECIPE_DIR/convert_ckpt_to_hf.py" "$ITER" "$OUT/Moonlight-16B-A3B" "$MODELS_DIR/Moonlight-16B-A3B"
    fi
fi
[ -f "$DATA/batch.pt" ] || run "$RECIPE_DIR/make_replay_data.py" "$RUN/rollout_data/$ID.pt" "$DATA"
cat "$DATA/info.json"; du -sh "$OUT"/*
echo "next: sbatch -p $GPU_PARTITION -o <log> $RECIPE_DIR/convert_model_dirs.sbatch $OUT"

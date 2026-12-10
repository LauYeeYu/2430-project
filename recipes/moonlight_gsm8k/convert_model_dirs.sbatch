#!/bin/bash
#SBATCH --job-name=convert-moonlight
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=1000G
#SBATCH --exclusive
#SBATCH --time=01:00:00
# Convert <model-dir>/Moonlight-16B-A3B (HF) to <model-dir>/Moonlight-16B-A3B_torch_dist (recipe convert mode), for
# each model dir given (one 4-GPU node, ~5 min each). Replay runs train from such a dir.
#   sbatch -p "$GPU_PARTITION" -o <log> convert_model_dirs.sbatch <model-dir>...
# Model dirs must be under a bound path (MODELS_DIR, RUNS_DIR or CONTAINER_EXTRA_BINDS). run_base_gsm8k.sh converts
# MODELS_DIR itself on first use.
set -euo pipefail
if [ -z "${RECIPE_DIR:-}" ]; then
    RECIPE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
    if [ ! -f "$RECIPE_DIR/config.sh" ]; then
        RECIPE_DIR=$(dirname "$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')")
    fi
fi
source "$RECIPE_DIR/config.sh"
for MD in "$@"; do
    [ -f "$MD/Moonlight-16B-A3B_torch_dist/latest_checkpointed_iteration.txt" ] && continue
    rm -rf "$MD/Moonlight-16B-A3B_torch_dist" "$MD/Moonlight-16B-A3B_torch_dist.lock"
    bash "$RECIPE_DIR/container.sh" python -u \
        "$RECIPE_DIR/run_moonlight_16b_a3b_gsm8k_colocate.py" \
        --mode convert --num-nodes 2 --model-name Moonlight-16B-A3B --model-dir "$MD"
    test -f "$MD/Moonlight-16B-A3B_torch_dist/latest_checkpointed_iteration.txt"
    du -sh "$MD/Moonlight-16B-A3B_torch_dist"
done

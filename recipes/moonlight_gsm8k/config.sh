# Site settings for this recipe, sourced by every script here (and by container.sh inside Slurm job steps).
# Put your values in config.local.sh next to this file (git-ignored; start from config.fasrc.sh), or export them
# beforehand, or point RECIPE_CONFIG at another file. Required:
#   MILES_SIF      Miles Singularity/Apptainer image (radixark/miles; docs/reproduce_expert_relocation.md)
#   EFFICIENT_RL   checkout providing third_party/miles and third_party/sglang (bound over the image's copies)
#   MODELS_DIR     holds Moonlight-16B-A3B/ (HF) and Moonlight-16B-A3B_torch_dist/ (converted)
#   DATA_DIR       GSM8K train.jsonl, test.jsonl, manifest.json (prepare_data.py)
#   RUNS_DIR       run outputs
#   GPU_PARTITION  Slurm partition with 4x H100 nodes;  CPU_PARTITION  partition for small CPU jobs
# Optional: CONTAINER_RUNTIME (singularity), CONTAINER_HOME, CONTAINER_EXTRA_BINDS (space-separated), SLURM_ACCOUNT.
RECIPE_DIR=${RECIPE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
REPO_DIR=${REPO_DIR:-$(cd "$RECIPE_DIR/../.." && pwd)}
_cfg=${RECIPE_CONFIG:-$RECIPE_DIR/config.local.sh}
if [ -f "$_cfg" ]; then
    # shellcheck source=/dev/null
    source "$_cfg"
fi
for _v in MILES_SIF EFFICIENT_RL MODELS_DIR DATA_DIR RUNS_DIR GPU_PARTITION CPU_PARTITION; do
    if [ -z "${!_v:-}" ]; then
        echo "config: $_v is not set (copy $RECIPE_DIR/config.fasrc.sh to config.local.sh and edit it)" >&2
        if [[ $- == *i* ]]; then return 1; else exit 1; fi
    fi
done
CONTAINER_RUNTIME=${CONTAINER_RUNTIME:-singularity}
SLURM_ACCOUNT_ARGS=()
if [ -n "${SLURM_ACCOUNT:-}" ]; then SLURM_ACCOUNT_ARGS=(--account "$SLURM_ACCOUNT"); fi
export RECIPE_DIR REPO_DIR MILES_SIF EFFICIENT_RL MODELS_DIR DATA_DIR RUNS_DIR GPU_PARTITION CPU_PARTITION \
    CONTAINER_RUNTIME
unset _cfg _v

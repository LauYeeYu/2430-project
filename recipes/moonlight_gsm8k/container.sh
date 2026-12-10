#!/bin/bash
# Run a command inside the Miles image with this repo, the Miles/SGLang sources and the storage of config.sh bound
# at their host paths. Run it inside a Slurm allocation (job steps use it); without arguments it opens a shell.
#   bash container.sh python -c 'import miles'
set -euo pipefail
RECIPE_DIR=${RECIPE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
source "$RECIPE_DIR/config.sh"
if [ "$#" -eq 0 ]; then set -- /bin/bash; fi
# HOME (and with it the Triton/Inductor/SGLang compile caches under ~/.cache) is node-local per job: ranks on two
# nodes compiling into one cold cache on NFS race (FileNotFoundError on *.ttir/*.source at the first train step).
# Downloads and built extensions stay on shared storage.
home=${CONTAINER_HOME:-${TMPDIR:-/tmp}/miles-home-$USER-${SLURM_JOB_ID:-nojob}}
shared=${CONTAINER_CACHE:-$RUNS_DIR/.container-cache/$USER}
mkdir -p "$home/.cache" "$shared" "$RUNS_DIR" "$MODELS_DIR" "$DATA_DIR"  # bind sources must exist
binds=(--bind "$REPO_DIR" --bind "$MODELS_DIR" --bind "$DATA_DIR" --bind "$RUNS_DIR"
       --bind "$EFFICIENT_RL/third_party/miles:/root/miles"
       --bind "$EFFICIENT_RL/third_party/sglang:/sgl-workspace/sglang")
for b in ${CONTAINER_EXTRA_BINDS:-}; do binds+=(--bind "$b"); done
envs=(--env "XDG_CACHE_HOME=$home/.cache" --env "HF_HOME=$shared/huggingface"
      --env "TORCH_EXTENSIONS_DIR=$shared/torch_extensions" --env "MILES_SRC_DIR=/root/miles")
# --cleanenv drops the host environment; pass on what the recipe reads.
for name in $(compgen -e); do
    case $name in
        CUDA_VISIBLE_DEVICES|RECIPE_DIR|REPO_DIR|MODELS_DIR|DATA_DIR|RUNS_DIR|EXPERT_RELOC_*|ROLLOUT_SCHED_*|NCCL_*|GLOO_SOCKET_IFNAME)
            envs+=(--env "$name=${!name}") ;;
    esac
done
exec "$CONTAINER_RUNTIME" exec --nv --cleanenv "${binds[@]}" "${envs[@]}" --home "$home" --pwd /root/miles \
    "$MILES_SIF" "$@"

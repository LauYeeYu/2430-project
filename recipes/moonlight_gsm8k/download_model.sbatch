#!/bin/bash
#SBATCH --job-name=dl-moonlight-16b-a3b
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
# Download moonshotai/Moonlight-16B-A3B (base, ~32 GB bf16) into MODELS_DIR at the revision the 2026-11 runs used.
#   sbatch -p "$CPU_PARTITION" -o "$MODELS_DIR/download-%j.log" download_model.sbatch [revision]
# The image's Python has huggingface_hub; container.sh does not need GPUs for this.
set -euo pipefail
if [ -z "${RECIPE_DIR:-}" ]; then
    RECIPE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
    if [ ! -f "$RECIPE_DIR/config.sh" ]; then
        RECIPE_DIR=$(dirname "$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')")
    fi
fi
source "$RECIPE_DIR/config.sh"
REVISION=${1:-476b36a473d4467f94469414bef6cee75c9c8172}
mkdir -p "$MODELS_DIR"
echo "Download job $SLURM_JOB_ID began $(date -Is) on $(hostname)"
bash "$RECIPE_DIR/container.sh" python -u -c "
from huggingface_hub import snapshot_download
import json, pathlib
repo, sha = 'moonshotai/Moonlight-16B-A3B', '$REVISION'
path = pathlib.Path('$MODELS_DIR') / 'Moonlight-16B-A3B'
snapshot_download(repo, revision=sha, local_dir=path, max_workers=4)
(path / 'revision.json').write_text(json.dumps({'name': repo, 'revision': sha}) + '\n')
print('done', repo, sha, len(list(path.glob('*.safetensors'))), 'shards')
"
echo "Download job finished $(date -Is)"

#!/bin/bash
#SBATCH --job-name=miles-2nodes
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:4
#SBATCH --mem=1280G
#SBATCH --exclusive
#SBATCH --time=10:00:00
# Two-node (2 x 4 H100) allocation that the recipe's job steps run in. It only holds the nodes; runs attach to it
# with srun --jobid. Submit with your GPU partition and a log path, e.g.
#   sbatch -p "$GPU_PARTITION" -t 04:00:00 -o "$RUNS_DIR/allocation-%j.log" allocate-2nodes.sbatch
# FASRC kempner_h100_priority allows at most 16 cores and 328G per GPU (Ray nodes take 56 CPUs).
# Release it (scancel) as soon as the runs finish.
set -euo pipefail
echo "Allocation $SLURM_JOB_ID started $(date -Is)"
scontrol show hostnames "$SLURM_JOB_NODELIST"
srun --ntasks=2 --ntasks-per-node=1 --cpus-per-task=1 bash -c 'echo "$(hostname): $(nvidia-smi -L | wc -l) GPUs"'
echo "Ready $(date -Is). Holding the allocation until its time limit or scancel."
sleep infinity

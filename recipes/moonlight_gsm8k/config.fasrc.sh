# Settings used for the 2026-11 runs on Harvard FASRC (Kempner H100 nodes). Copy to config.local.sh and edit.
# Each value can also be overridden from the environment (e.g. RUNS_DIR=... for a separate test area).
MILES_SIF=${MILES_SIF:-/n/holylfs06/LABS/kempner_project_f/Lab/containers/miles/miles.sif}
EFFICIENT_RL=${EFFICIENT_RL:-/n/holylfs06/LABS/kempner_project_f/Lab/xjiang/efficient-rl}
MODELS_DIR=${MODELS_DIR:-/n/holylabs/LABS/yu_lab/Lab/xjiang/models}
DATA_DIR=${DATA_DIR:-/n/holylfs06/LABS/kempner_project_f/Lab/datasets/gsm8k}
RUNS_DIR=${RUNS_DIR:-/n/holylabs/LABS/yu_lab/Lab/xjiang/runs}
GPU_PARTITION=${GPU_PARTITION:-kempner_h100_priority}
CPU_PARTITION=${CPU_PARTITION:-test}

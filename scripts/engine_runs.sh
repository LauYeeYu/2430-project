#!/usr/bin/env bash
# Traced runs of the real SGLang engine on GRPO-style workloads, on one idle GPU.
#
# Usage: scripts/engine_runs.sh <host-tag> <hf-model> [workload...]
#   workloads: grpo512 longprompt_mixed grpo256_longout mixed2 (default: all)
#   -> data/engine_runs/<host-tag>[-tp<N>]/<model>_<workload>/{run.json,steps.jsonl} (+ clocks)
# Output lengths are fixed per request (ignore_eos), so each workload is reproducible.
# GPUS, TP and SERVER_ARGS as in scripts/profile_steps.sh (use the same values).
set -euo pipefail
cd "$(dirname "$0")/.."
host=$1 m=$2
shift 2
source scripts/gpu_env.sh
TP=${TP:-1}
if ((TP > 1)); then host=$host-tp$TP; fi
sargs=(--server-arg "tp_size=$TP")
for kv in ${SERVER_ARGS:-}; do sargs+=(--server-arg "$kv"); done
mkdir -p data/engine_runs/"$host"
workloads=("$@")
((${#workloads[@]})) || workloads=(grpo512 longprompt_mixed grpo256_longout mixed2)
for w in "${workloads[@]}"; do
    case $w in
        grpo512) args="--n-prompts 64 --n-samples 8" ;;
        longprompt_mixed) args="--n-prompts 128 --n-samples 4 --prompt-median 2000 --out-median 500
            --out-sigma 0.7 --max-out 4096 --seed 1 --server-arg enable_mixed_chunk=true" ;;
        grpo256_longout) args="--n-prompts 32 --n-samples 8 --out-median 2500 --out-sigma 0.9
            --max-out 16384 --seed 2" ;;
        mixed2) args="--n-prompts 96 --n-samples 8 --prompt-median 1200 --out-median 800
            --out-sigma 0.8 --max-out 6144 --seed 3 --server-arg enable_mixed_chunk=true" ;;
        *) echo "unknown workload $w" >&2; exit 1 ;;
    esac
    out=data/engine_runs/$host/$(basename "$m")_$w
    # shellcheck disable=SC2086  # args is a word list
    NGPUS=$TP CLOCK_LOG=$out.clocks.csv scripts/run_on_idle_gpu.sh "${GPUS:-0 1}" \
        $PY -m rollout_sched.perf.engine_run --model-path "$m" --out-dir "$out" $args \
        "${sargs[@]}" >"$out.log" 2>&1 || { tail -30 "$out.log"; exit 1; }
    echo "$out: $(grep -o '"wall_s": [0-9.]*' "$out.log")"
done

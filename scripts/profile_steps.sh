#!/usr/bin/env bash
# Profile SGLang step times on one idle GPU of this host.
#
# Usage: scripts/profile_steps.sh <host-tag> <hf-model> <case-set>...
#   case sets (rollout_sched.perf.cases): main probe sharing denseR bigdecode
#   -> data/profiles/<host-tag>[-tp<N>]/[<set>_]<model>.jsonl (+ clocks_*.csv)
# GPUS="0 1" (default) lists the GPUs this host lets us use.
# TP=<N> profiles with tensor parallelism on N idle GPUs from GPUS (default 1).
# SERVER_ARGS="key=value ..." sets SGLang ServerArgs fields; use the RL rollout's
#   engine settings, e.g. "mem_fraction_static=0.85 attention_backend=flashinfer".
set -euo pipefail
cd "$(dirname "$0")/.."
host=$1 m=$2
shift 2
source scripts/gpu_env.sh
TP=${TP:-1}
if ((TP > 1)); then host=$host-tp$TP; fi
sargs=(--tp-size "$TP")
for kv in ${SERVER_ARGS:-}; do sargs+=(--server-arg "$kv"); done
mkdir -p data/profiles/"$host" data/cases
for set in "$@"; do
    cases=data/cases/$set.jsonl
    [[ -s $cases ]] || $PY -m rollout_sched.perf.cases --set "$set" --out "$cases"
    prefix=${set}_
    [[ $set == main ]] && prefix=""
    out=data/profiles/$host/${prefix}$(basename "$m").jsonl
    rm -f "$out"
    NGPUS=$TP CLOCK_LOG=data/profiles/$host/clocks_${prefix}$(basename "$m").csv \
        scripts/run_on_idle_gpu.sh "${GPUS:-0 1}" $PY -m rollout_sched.perf.bench_sglang \
        --model-path "$m" --cases "$cases" --out "$out" "${sargs[@]}" >"$out.log" 2>&1 ||
        { rc=$?; tail -20 "$out.log"; exit "$rc"; }  # 75: GPUs busy, retry later
    echo "$out: $(($(wc -l <"$out") - 1)) steps"
done

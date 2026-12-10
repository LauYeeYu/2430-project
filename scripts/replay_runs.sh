#!/usr/bin/env bash
# Replay steps of the RL length trace through the real SGLang engine under one policy, on idle GPUs.
#
# Usage: KV=<tokens> scripts/replay_runs.sh <host-tag> <hf-model> <config> <steps> [<steps>...]
#   config: a label of rollout_sched.study_settings, e.g. default/clip=stock/graphs=stock or
#           ours/cap=256/floor=auto/clip=stock/check=1/retract=length
#   steps:  e.g. 60-62,120; one engine launch per argument (settings that change between epochs,
#           e.g. clip=mean, need one launch per epoch)
#   -> data/replay/<host-tag>[-tp<N>]/<model>/<config slug>_kv<KV>[_<hash of SERVER_ARGS>]
#      [_rep<REPLICA>of<REPLICAS>][_<RUN_TAG>]/
#      {runs.jsonl (one line per step), trace_<steps>.jsonl, events_<steps>.jsonl, log}
# RUN_TAG (optional) names a separate output directory, e.g. RUN_TAG=r2 for a repeat of runs
# whose first results must be kept, or RUN_TAG=epoch5 for another set of steps.
# REPLICAS=<R> REPLICA=<i> (optional) replays replica i's share of each step under a fixed
# placement over R data-parallel replicas (config default/... or fleet/...; see replay_run).
# KV (required): the KV pool (max_total_tokens) of every launch. Use the same value for every
# policy you compare, one that every launch can hold (SGLang reserves 2 MiB per unit of the
# largest decode CUDA-graph batch size before it sizes its own pool, so a larger graph limit
# leaves less: 803,423 -> 793,288 tokens on one H200 for graphs up to 1,024; replay_run compare
# warns when launches got different pools).
# COMPARE=1 simulates the steps afterwards (off the GPU lock), next to the default config's
# runs with the same KV, SERVER_ARGS and RUN_TAG if there are any. GPUS, TP and SERVER_ARGS as
# in scripts/engine_runs.sh; no TP on rtx6000* hosts (PCIe only). Exits 75 when the GPUs are
# busy (scripts/run_on_idle_gpu.sh), so a queue can retry later.
set -euo pipefail
cd "$(dirname "$0")/.."
host=$1 m=$2 config=$3
shift 3
: "${KV:?set KV=<tokens>, the KV pool of every launch (the same for every policy compared)}"
source scripts/gpu_env.sh
TP=${TP:-1}
if ((TP > 1)); then
    [[ $host == rtx6000* ]] && { echo "no tensor parallelism on $host (PCIe only)" >&2; exit 1; }
    host=$host-tp$TP
fi
extra=(--tp "$TP" --host "$host" --kv "$KV")
REPLICAS=${REPLICAS:-1}
REPLICA=${REPLICA:-0}
((REPLICAS > 1)) && extra+=(--replicas "$REPLICAS" --replica "$REPLICA")
for kv in ${SERVER_ARGS:-}; do extra+=(--server-arg "$kv"); done
slug() { tr '/' '_' <<<"$1" | tr -d '='; }
suffix=_kv$KV${SERVER_ARGS:+_$(sha1sum <<<"$SERVER_ARGS" | cut -c1-8)}
((REPLICAS > 1)) && suffix+=_rep${REPLICA}of$REPLICAS
suffix+=${RUN_TAG:+_$RUN_TAG}
dir=data/replay/$host/$(basename "$m")
out=$dir/$(slug "$config")$suffix
mkdir -p "$out"
touch "$out/log"
study=${STUDY:-data/length_study_raw/length_study}  # STUDY: another length study, e.g. data/length_study_moonlight
for steps in "$@"; do
    n0=$(wc -l <"$out/log")
    NGPUS=$TP CLOCK_LOG=$out/clocks_$steps.csv scripts/run_on_idle_gpu.sh "${GPUS:-0 1}" \
        "$PY" -m rollout_sched.perf.replay_run run "$study" --model-path "$m" --config "$config" \
        --steps "$steps" --out-dir "$out" "${extra[@]}" \
        >>"$out/log" 2>&1 || { rc=$?; tail -30 "$out/log"; exit "$rc"; }
    tail -n +"$((n0 + 1))" "$out/log" | grep -E "^step " || true
done
if [[ -n "${COMPARE:-}" ]]; then
    runs=("$out/runs.jsonl")
    base=$dir/$(slug default/clip=stock/graphs=stock)$suffix/runs.jsonl
    [[ -f $base && $base != "${runs[0]}" ]] && runs+=("$base")
    "$PY" -m rollout_sched.perf.replay_run compare "$study" "${runs[@]}" | tee -a "$out/log"
fi

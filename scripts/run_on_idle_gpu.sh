#!/usr/bin/env bash
# Run a command on idle GPUs, one job at a time per host.
#
# Usage: scripts/run_on_idle_gpu.sh "<allowed gpu indices>" <command> [args...]
#   e.g. scripts/run_on_idle_gpu.sh "0 1" python -m rollout_sched.perf.bench_sglang ...
#
# A GPU counts as idle when it has no compute processes and < IDLE_MIB MiB used.
# A job gets NGPUS idle GPUs (default 1; N for tensor parallelism of size N) as
# CUDA_VISIBLE_DEVICES. Set CLOCK_LOG=<file> to record their clocks and power.
# Jobs from this script are serialized with a host-local lock (waiting up to
# LOCK_WAIT seconds for it), so we never run more than one job at once.
# Exits 75 (EX_TEMPFAIL) if fewer than NGPUS allowed GPUs are idle.
set -euo pipefail

allowed="$1"
shift
idle_mib="${IDLE_MIB:-1024}"
ngpus="${NGPUS:-1}"
lock="/tmp/${USER}-run_on_idle_gpu.lock"

exec 9>"$lock"
if ! flock -w "${LOCK_WAIT:-120}" 9; then
    echo "another job from this script is running on $(hostname); not starting" >&2
    exit 75
fi

busy_uuids=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
idle=()
while IFS=', ' read -r idx uuid used; do
    [[ " $allowed " == *" $idx "* ]] || continue
    if [[ -z "$busy_uuids" || "$busy_uuids" != *"$uuid"* ]] && ((used < idle_mib)); then
        idle+=("$idx")
    fi
done < <(nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits)

if ((${#idle[@]} < ngpus)); then
    echo "fewer than $ngpus idle GPUs among [$allowed] on $(hostname)" >&2
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv >&2
    exit 75
fi

pick=$(IFS=,; echo "${idle[*]:0:ngpus}")
echo "running on $(hostname) GPU $pick" >&2
export CUDA_VISIBLE_DEVICES="$pick"
# Optionally log the GPUs' clocks and power while the job runs.
if [[ -n "${CLOCK_LOG:-}" ]]; then
    nvidia-smi -i "$pick" -lms 250 --format=csv \
        --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_event_reasons.active \
        > "$CLOCK_LOG" 9>&- &
    smi=$!
    trap 'kill $smi 2>/dev/null' EXIT
fi
# The lock fd stays with this script; children (e.g. SGLang's subprocesses,
# which may outlive the job briefly) must not hold it.
"$@" 9>&-

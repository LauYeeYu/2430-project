#!/usr/bin/env bash
# The Moonlight design ladder in the simulator (rollout_sched.study_replicas): two data-parallel
# engines, each running a fixed contiguous half of every step's prompts (Miles' dataset split), a
# step lasting as long as the slower one. Miles' rollout is the baseline; Designs 1, 2, 3, 4 and 6
# are added one by one, each is left out of the full design, and Design 3 is also added before
# Design 2. Design 5 (decode CUDA graphs up to 1,024) is in every row, the baseline too; Design 7
# (light engines) is out of scope. Then the report (rollout_sched.ladder_report).
#
# Usage: scripts/moonlight_ladder.sh [workers]   (from any directory; CPU only; not on hdd)
# Env: MODEL (Moonlight-16B-A3B; Qwen3-8B stands in until its step model exists), HOST
# (fasrc-h100-tp4), STUDY (data/length_study_moonlight), KVS (656000,860314: KV pool per engine), STEPS (all, or e.g. 26-28,55-57),
# OUT (data/settings_moonlight), PY (python).
# Writes $OUT/families.tsv, $OUT/labels.txt, $OUT/ladder.json and $OUT/ladder.md.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
W=${1:-32}
MODEL=${MODEL:-Moonlight-16B-A3B}
HOST=${HOST:-fasrc-h100-tp4}
KVS=${KVS:-656000,860314}
STEPS=${STEPS:-all}
OUT=${OUT:-data/settings_moonlight}
T=${STUDY:-data/length_study_moonlight}  # the v2-reloc run; v2-default: data/length_study_moonlight_v2default
mkdir -p "$OUT"

# Miles: SGLang's own admission with at most 512 requests running per engine
# (sglang_server_concurrency), a freed slot refilled at the next iteration, SGLang's stock
# reservation (all of max_new_tokens = 1,024) and no priority between prompts.
BASE=default/clip=stock/graphs=all/running=512
# One engine of the fleet: cap, Design 1 (rank=1: longest first, score max_all), the cap applied
# also without a ranking (unranked=1, as Miles does in epoch 1), Design 3 (gate=shadow: admission
# in batches of floor=auto) or SGLang's own admission (gate=sglang), Design 4 (clip=emean: the
# previous epoch's mean length reserved) and Design 6 (keep=1: the prompts' KV kept).
f() { echo "fleet/split=dataset/cap=$1/rank=$2/unranked=$3/gate=$4/clip=$5/keep=$6"; }
# Design 2: the same with the cap picked per epoch over no cap and 128..768 in steps of 64 (no cap
# first: it wins ties and runs epoch 1, which has no ranking, so no cap by Design 2's rule).
d2() {
    local out=("$(f all "$@")") c
    for c in $(seq 128 64 768); do out+=("$(f "$c" "$@")"); done
    (IFS=,; echo "${out[*]}")
}
row() { printf '%s\t%s\t%s\n' "$@"; }
{
    row ladder "Miles (baseline)" "$BASE"
    row ladder "+D1 longest first" "$(f 512 1 1 sglang stock 0)"
    row ladder "+D2 cap replayed" "$(d2 1 0 sglang stock 0)"
    row ladder "+D3 admission in batches" "$(d2 1 0 shadow stock 0)"
    row ladder "+D4 reservation: last epoch's mean" "$(d2 1 0 shadow emean 0)"
    row ladder "+D6 keep prompts (full design)" "$(d2 1 0 shadow emean 1)"
    row loo "full design" "$(d2 1 0 shadow emean 1)"
    row loo "without D1 (dataset order)" "$(d2 0 0 shadow emean 1)"
    row loo "without D2 (cap 512 always)" "$(f 512 1 1 shadow emean 1)"
    row loo "without D3 (SGLang's admission)" "$(d2 1 0 sglang emean 1)"
    row loo "without D4 (stock reservation)" "$(d2 1 0 shadow stock 1)"
    row loo "without D6 (LRU eviction)" "$(d2 1 0 shadow emean 0)"
    row order "+D1 longest first" "$(f 512 1 1 sglang stock 0)"
    row order "+D3 admission in batches (cap 512)" "$(f 512 1 1 shadow stock 0)"
    row order "+D2 cap replayed" "$(d2 1 0 shadow stock 0)"
    row check "Miles as fleet/cap=512/rank=0/unranked=1/gate=sglang" "$(f 512 0 1 sglang stock 0)"
} >"$OUT/families.tsv"
cut -f3 "$OUT/families.tsv" | tr , '\n' | sort -u >"$OUT/labels.txt"

$PY -m rollout_sched.study_replicas $T --replicas 2 --host "$HOST" --model "$MODEL" --kvs "$KVS" \
    --steps "$STEPS" --configs "@$OUT/labels.txt" --workers "$W" --out "$OUT/ladder.json"
$PY -m rollout_sched.ladder_report "$OUT/ladder.json" "$OUT/families.tsv" --out "$OUT/ladder.md" \
    >/dev/null
echo "wrote $OUT/ladder.md"

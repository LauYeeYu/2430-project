# Online expert relocation (`expert_reloc`)

Dynamic placement of MoE routed experts across expert-parallel GPUs during RL training with Miles + Megatron
(Moonlight-16B-A3B, TP4 x DP2, EP8 over two 4-GPU nodes). Code: `src/expert_reloc/`; recipe:
`recipes/moonlight_gsm8k/`; how to rerun the experiment: [`reproduce_expert_relocation.md`](reproduce_expert_relocation.md).

## What it does

Before every actor -> SGLang weight update (or before each step in train-only replay runs):

1. **Traffic.** The router hook records, per MoE layer and per router call, how many (token, expert) pairs each rank
   routes to each logical expert. Ranks are grouped into nodes; one *call* = one micro-batch pair across nodes.
2. **Estimate.** Each step's calls enter a pool with total weight 1; older steps decay by `EXPERT_RELOC_DECAY`
   (default 0.7, last 8 steps) — an exponentially decreasing average over past steps.
3. **Placement.** Rank 0 runs the swap local search of `src/expert_reloc/placement.py` per layer, starting from the current
   placement: minimize the weighted mean over calls of the busiest GPU's cross-node receive; best swap first, at most
   `EXPERT_RELOC_MAX_SWAPS` (8) per layer, only if it improves by `EXPERT_RELOC_MIN_GAIN` (0.5%).
4. **Migration.** Moved experts' bf16 weights, fp32 master weights and Adam moments go to their new GPU with batched
   NCCL P2P (sent as bytes; the optimizer keeps some state in int16). The colocated CPU weight backup is refreshed.
5. **Routing / export.** The router stays in logical ids (its weights, expert bias and optimizer state never move);
   its probs/routing map are re-indexed into physical slots before dispatch. The weight update converts and gathers
   experts under physical slot names and renames them to logical HF ids at the iterator output, so SGLang always
   holds the original layout.

Requirements: PP 1, expert-tensor-parallel 1, expert-data-parallel 1, resident trainer (`--no-offload-train`), no
reference/teacher/old-actor model (drop the zero-coefficient KL term).

## Use (Moonlight recipe)

Recipe options `--expert-reloc ema|static|off`, `--expert-reloc-init <placement.json|random:SEED>`; tunables as
`EXPERT_RELOC_*` environment variables (see `miles_plugin.py`). Per-relocation records (objective, swaps, GiB moved,
seconds, full placement) go to `<run>/expert_reloc/expert_reloc.jsonl`. From `recipes/moonlight_gsm8k/`:

```bash
EXTRA_ARGS="--expert-reloc ema --drop-kl-metric" TRAIN_EXTRA="--log-probs-backend fused --skip-actor-forward-only" bash run_base_gsm8k.sh <alloc> epochs
```

A relocation run's checkpoints store experts in their relocated slots (the router stays in logical ids).
`prepare_replay_model.sh` restores the original numbering from `expert_reloc.jsonl` (`reloc_placement_at.py`).

## Tests

| Test | Result |
|---|---|
| unit (`tests/test_expert_reloc_placement.py`) | swap search, pool decay, slot moves; 7 pass |
| replay, random initial placement (1646 slots moved) | step-1 train/rollout log-prob diff 0.090096 vs 0.090102 without relocation |
| full pipeline `--check-weight-update-equal`, random placement | SGLang weights equal the original checkpoint after the first update |
| replay (64 prompts, same batch every step), online from default | actor 5.3 s -> 4.4 s (static ls 4.6 s); moves 35 / 11 / 2.7 / 0.4 GiB, 0.78 / 0.21 / 0.08 / 0.05 s |
| full pipeline smoke, 3 steps x 256 prompts, online | 2 relocations (36 GiB in 1.4 s, then 11 GiB in 0.3 s); rollouts healthy after relocated updates (log-prob diff 0.051, 0.048) |

## Results

Replay from the relocation run's epoch-3 checkpoint on its step-86 batch (256 prompts, 694K tokens), identical
data and weights: actor train time 14.83 s (default layout) vs 12.26 s (relocated, -17.3%; tokens/s +20.9%);
online from the default layout it converges within 3 steps. End to end this is about -3.8% of an epoch-3 step
(64.9 s). Details and the 3-epoch pair: [`reproduce_expert_relocation.md`](reproduce_expert_relocation.md#our-results-2026-11-30-fasrc).

Open: with a random initial placement the step-1 grad norm differs by 3.4% (78.2 vs 75.6; static ls checkpoint: 0.6%)
while the forward matches; likely backward summation order under a very different token->GPU layout, not yet proven.

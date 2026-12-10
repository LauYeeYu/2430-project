# Reproducing the expert relocation experiment

This guide reruns our measurement of online MoE expert relocation (`src/expert_reloc`, design in
[`expert_relocation.md`](expert_relocation.md)) on GRPO training of Moonlight-16B-A3B on GSM8K. It has two modes:

- **End to end (e2e):** two full 3-epoch RL runs, identical except that the second relocates experts online. This
  shows relocation inside the real loop: rollouts, training and weight updates to SGLang.
- **Replay:** trainer-only runs on one saved rollout batch, starting from the same weights, with and without
  relocation. Every step sees identical data, so the speed difference comes from relocation alone. Use this for the
  headline speed number.

Everything runs from this repository plus the Miles container. The recipe lives in
[`recipes/moonlight_gsm8k/`](../recipes/moonlight_gsm8k/).

## What you need

**Hardware and scheduler**
- Slurm, with 2 nodes of 4× H100 80 GB each (NVLink within a node). One run takes both nodes.
- InfiniBand between the nodes. `cluster_node.py` uses every active 400 Gb/s port and checks that the GPUs are
  H100s; edit `_ib_devices()` and the H100 check there for other hardware.
- Singularity or Apptainer (`CONTAINER_RUNTIME`, default `singularity`).
- `python3` >= 3.10 on the login and CPU nodes: the supervisors and comparison scripts run on the host, not in the
  container (on FASRC the system python3 is 3.6; we used a conda python3).
- A partition for small CPU jobs. These run the supervisors and data, model and checkpoint preparation; the largest
  needs 240 GB RAM.

**Storage**

| Item | Size |
|---|---|
| Container image | ~25 GB |
| HF model | 32 GB |
| Converted model (torch_dist) | 30 GB |
| One training checkpoint (weights plus Adam state; only the latest is kept) | ~180 GB |
| Rollout dumps per 3-epoch run | ~1 GB |
| Each replay model (HF plus converted) | 60 GB |

**Sources** (the exact versions behind our numbers)

| What | Version | Where |
|---|---|---|
| Miles container | `radixark/miles@sha256:eee70310d26e43cb7c90d9d558a62a0db8af4d0190f49b3ba752b55fee8a4639` | [Docker Hub](https://hub.docker.com/r/radixark/miles); build recipe [`recipes/moonlight_gsm8k/miles.def`](../recipes/moonlight_gsm8k/miles.def); [Miles install docs](https://miles.radixark.com/docs/getting-started/installation) |
| Miles and SGLang source | `KempnerInstitute/efficient-rl` commit `d20c86c5da5a9bb2022afedfd791847ea39e82e1`: `third_party/miles` and `third_party/sglang`, with no local edits | [efficient-rl](https://github.com/KempnerInstitute/efficient-rl) (private; ask the Kempner efficient-rl team for access). Subtrees imported from [radixark/miles](https://github.com/radixark/miles) `35d61de2` and [sgl-project/sglang](https://github.com/sgl-project/sglang) `eece6e93`, plus later Kempner commits. |
| Megatron-LM | the copy in the container (`/root/Megatron-LM`) | — |
| Model | `moonshotai/Moonlight-16B-A3B` revision `476b36a473d4467f94469414bef6cee75c9c8172` | [Hugging Face](https://huggingface.co/moonshotai/Moonlight-16B-A3B) |
| Data | `openai/gsm8k` (main) revision `740312add88f781978c0658806c59bc2815b9866` | [Hugging Face](https://huggingface.co/datasets/openai/gsm8k) |
| Relocation plugin and recipe | this repository | `src/expert_reloc/`, `recipes/moonlight_gsm8k/` |

`container.sh` binds `EFFICIENT_RL/third_party/miles` over the image's `/root/miles` and
`EFFICIENT_RL/third_party/sglang` over `/sgl-workspace/sglang`. The code that runs is therefore that commit, not the
image's own copies. Every run logs the efficient-rl and repo commits (plus any local edits) at the top of
`logs/pipeline-supervisor.log`.

## One-time setup

All commands run on a login node, from `recipes/moonlight_gsm8k/`.

**1. Configure.** Copy the example config and point it at your paths and partitions:
```bash
cp config.fasrc.sh config.local.sh
```
`config.local.sh` is git-ignored. It holds:
- `MILES_SIF`: the container image.
- `EFFICIENT_RL`: the source checkout.
- `MODELS_DIR`, `DATA_DIR`, `RUNS_DIR`: storage.
- `GPU_PARTITION`, `CPU_PARTITION`: Slurm partitions; optionally `SLURM_ACCOUNT`.

`config.sh` documents every setting. Load it into your shell for the commands below:
```bash
source config.sh
```

**2. Container.** Build the image once. The `%post` step makes `/root` readable for non-root users:
```bash
singularity build "$MILES_SIF" miles.def
```

**3. Miles and SGLang source:**
```bash
git clone git@github.com:KempnerInstitute/efficient-rl.git "$EFFICIENT_RL"
```
```bash
git -C "$EFFICIENT_RL" checkout d20c86c5da5a9bb2022afedfd791847ea39e82e1
```

**4. Data.** Writes `train.jsonl`, `test.jsonl` and `manifest.json` into `DATA_DIR`. The files come out
byte-identical to ours: train sha256 `d6e8db52…`, test `164b9f76…`. The recipe refuses data whose checksums differ
from the manifest.
```bash
sbatch -p "$CPU_PARTITION" -c 4 --mem=16G -t 30 -o "$RUNS_DIR/prepare-data-%j.log" --wrap "bash $PWD/container.sh python $PWD/prepare_data.py"
```

**5. Model.** About 32 GB, into `MODELS_DIR/Moonlight-16B-A3B`:
```bash
sbatch -p "$CPU_PARTITION" -o "$RUNS_DIR/download-%j.log" download_model.sbatch
```
The first training run converts it to `MODELS_DIR/Moonlight-16B-A3B_torch_dist` on one node (~10 min). To do that
ahead of time:
```bash
sbatch -p "$GPU_PARTITION" -o "$RUNS_DIR/convert-%j.log" convert_model_dirs.sbatch "$MODELS_DIR"
```

## Allocations

Every GPU run attaches to a 2-node allocation that only holds the nodes:
```bash
alloc=$(sbatch --parsable -p "$GPU_PARTITION" -t 06:00:00 -o "$RUNS_DIR/allocation-%j.log" allocate-2nodes.sbatch)
```
Runs are started by small supervisor jobs on `CPU_PARTITION` that wait for the allocation (`--dependency=after:$alloc+3`)
and drive it with `srun --jobid`. Cancel the allocation when the runs end (`scancel $alloc`), or queue a job that does
it, as in the examples below.

The recipe's training config is the same in both modes:
- Trainer: TP4 × DP2 for attention and EP8 for the 64 experts, kept resident on the GPUs.
- Rollout: two SGLang engines of TP4 × EP4, one per node, on the same GPUs. SGLang frees its KV cache while training.
- Batch: 256 prompts × 8 samples per step, responses capped at 1024 tokens, GPU Adam, lr 1e-6.
- Each step uses one forward pass, the fused log-prob kernel, and no KL term.

## E2E mode: the 3-epoch pair

`run_epochs_pair.sh` runs the default arm, deletes its checkpoint, then runs the relocation arm
(`--expert-reloc ema`) on the same allocation. Each run is about 87 steps (29 per epoch) and takes 1.8–2.5 h.
```bash
alloc=$(sbatch --parsable -p "$GPU_PARTITION" -t 06:00:00 -o "$RUNS_DIR/allocation-%j.log" allocate-2nodes.sbatch)
```
```bash
pair=$(sbatch --parsable -p "$CPU_PARTITION" -c 2 --mem=8G -t 06:30:00 --dependency=after:$alloc+3 -o "$RUNS_DIR/epochs-pair-%j.log" run_epochs_pair.sh $alloc)
```
```bash
sbatch -p "$CPU_PARTITION" -c 1 --mem=1G -t 5 --dependency=afterany:$pair -o /dev/null --wrap "scancel $alloc"
```
Outputs go to `RUNS_DIR/moonlight-16b-a3b-gsm8k-colocate-epochs-reloc-{default,reloc}/`:
- `metrics.csv`: every logged metric per step.
- `logs/train.log`: the full training log.
- `rollout_data/<step>.pt`: every rollout batch.
- `expert_reloc/expert_reloc.jsonl`: each relocation's swaps, GiB moved, seconds, predicted gain and full placement
  (reloc arm only).
- `checkpoints/`: kept for the reloc arm.

The pair log ends with `compare_epochs.py`'s per-epoch table; run it again any time with:
```bash
python3 compare_epochs.py <default-run> <reloc-run>
```

Settings, all optional environment variables:
- `NAME`: the run-name prefix.
- `EPOCHS`: number of epochs.
- `HOURS`: time cap per run.
- `ARMS`: which arms to run, and in what order.
- `KEEP_CHECKPOINTS=1`: keep the first arm's checkpoint.
- `EXPERT_RELOC_*`: relocation tunables (`DECAY`, `POOL_STEPS`, `MAX_SWAPS`, `MIN_GAIN`, `INTERVAL`); see
  `src/expert_reloc/miles_plugin.py`.

**Reading the result.** RL runs are not reproducible step for step: SGLang sampling isn't deterministic here, so even
with `--seed 42` the two arms diverge from the first batch. One run of a pair can also become unstable (see below).
Compare whole-step times only when both arms reached similar reward and response length. Otherwise compare trainer
tokens/s, or use replay mode.

## Replay mode: same data, same weights

1. **Build replay inputs from a finished run** (for example the e2e pair's reloc arm). This makes two things:
   - Its latest checkpoint as an HF model with the experts back in their original numbering, in
     `RUNS_DIR/replay-models/<name>/`. A relocation run saves experts in their relocated slots, so the script reads
     the placement in force at the save from the run's relocation log, undoes it, and keeps it as `placement.json`.
   - One of its rollout batches as `RUNS_DIR/replay-inputs/<name>-step<id>/` (default: the last step).
   ```bash
   prep=$(sbatch --parsable -p "$CPU_PARTITION" -o "$RUNS_DIR/prep-%j.log" prepare_replay_model.sh "$RUNS_DIR/moonlight-16b-a3b-gsm8k-colocate-epochs-reloc-reloc" ep3)
   ```
   ```bash
   conv=$(sbatch --parsable -p "$GPU_PARTITION" --dependency=afterok:$prep -o "$RUNS_DIR/convert-%j.log" convert_model_dirs.sbatch "$RUNS_DIR/replay-models/ep3")
   ```
   About 6 min on a CPU node, then 4 min on one GPU node.

2. **Run the arms** on one allocation. Each variant is `name@model[#recipe args]=<train args>`. All three start from
   the same weights and batch:
   - `def`: the default layout.
   - `ema`: starts from the run's final relocated layout and keeps adapting (steady state).
   - `ema0`: relocates online starting from the default layout.
   ```bash
   alloc=$(sbatch --parsable -p "$GPU_PARTITION" -t 01:30:00 --dependency=afterok:$conv -o "$RUNS_DIR/allocation-%j.log" allocate-2nodes.sbatch)
   ```
   ```bash
   F="--log-probs-backend fused --skip-actor-forward-only"; D=$(ls -d "$RUNS_DIR"/replay-inputs/ep3-step*)
   ```
   ```bash
   set=$(sbatch --parsable -p "$CPU_PARTITION" -c 2 --mem=8G -t 120 --dependency=after:$alloc+3 -o "$RUNS_DIR/replay-set-%j.log" --export=ALL,REPLAY_STEPS=6,REPLAY_PROFILE=0 run_replay_set.sh $alloc "$D" "def@ep3=$F" "ema@ep3#--expert-reloc ema --expert-reloc-init $RUNS_DIR/replay-models/ep3/placement.json=$F" "ema0@ep3#--expert-reloc ema=$F")
   ```
   ```bash
   sbatch -p "$CPU_PARTITION" -c 1 --mem=1G -t 5 --dependency=afterany:$set -o /dev/null --wrap "scancel $alloc"
   ```
   Each arm takes about 7–10 min, mostly startup. Runs land in `RUNS_DIR/moonlight-16b-a3b-gsm8k-colocate-replay-<name>/`.

3. **Compare.** Step 0 must show the same `lp diff` and grad norm in every arm, which confirms they share model and
   data. The steady state averages the steps after warm-up:
   ```bash
   python3 compare_replays.py "$RUNS_DIR"/moonlight-16b-a3b-gsm8k-colocate-replay-{def,ema,ema0}
   ```

`REPLAY_PROFILE=1` (the default) PyTorch-profiles the last step into `<run>/profile/`. Leave it off for timing.

## Our results (2026-11-30, FASRC)

**Replay**, from the epoch-3 checkpoint of the relocation run, on its step-86 batch (256 prompts × 8, 694K tokens),
6 steps:

| Arm | Actor train time (steps 2–5) | Trainer tokens/s | Step-0 grad norm / lp diff |
|---|---|---|---|
| def | 14.83 s | 46.8K | 0.6866 / 0.01123 |
| ema (epoch-3 layout, adapting) | **12.26 s (−17.3%)** | 56.6K (+20.9%) | 0.6859 / 0.01123 |
| ema0 (online from default) | 12.43 s (−16.2%); 12.31 s from step 3 on | 55.9K | 0.6867 / 0.01123 |

Relocation costs 0.06–0.13 s per step once settled. Starting from the default layout, ema0 moves 35 GiB in 0.9 s,
then 15 GiB, then about 1 GiB per step.

**E2E**, 3 epochs, 87 steps per arm:
- The reloc arm reached reward 0.95. Its epoch-3 step took 64.9 s: rollout 47.4 s, train 12.4 s, weight update
  1.1 s.
- Relocation settled within about 5 steps, at 3 swaps and ~0.09 s per step in epoch 3; 9.4 s in total over the run.
- Over steps 1–12, while both arms were still in a similar state, the trainer ran at 59.8K vs 50.6K tokens/s
  (−15% time per token).
- The default arm of this pair became unstable at step 4 (grad norm 463). The share of responses hitting the
  1024-token cap then rose from 30% to 60%, and reward stayed near 0.15. Its whole-step times are therefore not
  comparable.
- Combining the replay saving (−2.6 s per step) with the reloc arm's epoch-3 step gives about −3.8% end to end.

**Known instability.** All three of our 3-epoch runs had a grad-norm spike and reward dip in steps 2–8; two
recovered. Runs that don't recover generate long responses that hit the 1024-token cap and score 0. If you need both
e2e arms to learn, consider explicit `--clip-grad 1.0` or a longer cap, applied to both arms (via `TRAIN_EXTRA` /
`EXTRA_ARGS` in `run_epochs_pair.sh`).

## Files

| File | Role |
|---|---|
| `config.sh`, `config.fasrc.sh` | site settings (paths, partitions); `config.local.sh` is yours |
| `container.sh`, `miles.def` | run a command in the image with sources and storage bound; image build recipe |
| `allocate-2nodes.sbatch` | 2-node allocation that runs attach to |
| `prepare_data.py`, `download_model.sbatch`, `convert_model_dirs.sbatch` | data, model, HF → torch_dist conversion |
| `run_base_gsm8k.sh` | one run: `smoke` (3 steps), `check` (weight-update equality), `epochs`, `profile`, `replay` |
| `run_epochs_pair.sh`, `compare_epochs.py` | e2e mode |
| `prepare_replay_model.sh`, `reloc_placement_at.py`, `run_replay_set.sh`, `compare_replays.py` | replay mode |
| `run_moonlight_16b_a3b_gsm8k_colocate.py` | the Miles recipe (all training arguments) |
| `moonlight-16B-A3B.py`, `moonlight_spec.py` | Megatron model args and layer spec for Moonlight (MLA without query compression) |
| `run_pipeline.py`, `launch_slurm.py`, `cluster_node.py`, `watch_run.py`, `stall_guard.py`, `export_metrics.py` | supervisor: Ray cluster on the allocation, logging, stall/time limits, metrics.csv |
| `presave_prune.py` | deletes the previous checkpoint just before a save (one at a time) |
| `make_replay_data.py`, `convert_ckpt_to_hf.py`, `permute_hf_experts.py` | replay batch, checkpoint → HF, expert renumbering |
| `record_routing.py`, `record_routing_sglang.yaml` | optional `RECORD_ROUTING=1`: dump every token's routed experts |

Quick checks before spending GPU hours:
- `bash run_base_gsm8k.sh <alloc> smoke`: 3 steps.
- `EXTRA_ARGS="--drop-kl-metric --expert-reloc static --expert-reloc-init random:1" bash run_base_gsm8k.sh <alloc> check`:
  SGLang's weights must equal the checkpoint's after a relocated update.

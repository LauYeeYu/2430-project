# SHADOW: Scheduling with History-Aware Decoding and Online Expert Weight Relocation for MoE RL

CS 2430 project, Harvard, Fall 2026, by Yiyu Liu, Xuanlin Jiang and Kevin He.

Each step of reinforcement learning (RL) for large language models alternates rollout and
training, and both phases wait for stragglers. Rollout ends only when the step's longest response
finishes, and training a mixture-of-experts (MoE) model waits in every layer for the GPU whose
experts receive the most tokens. SHADOW shortens both waits with history that RL already produces.

- **Rollout scheduler.** RL rolls out the same prompts in every epoch, and a prompt's response
  lengths in one epoch predict its lengths in the next. The scheduler sits between the RL
  framework, Miles, and its SGLang engines and applies four designs:
  - *Longest first* starts the prompts with the longest past responses first.
  - *Batched admission* admits waiting requests only when a whole batch fits, so that each
    prefill, which pauses every running request, admits many requests.
  - *Mean-length reservation* reserves KV cache for the previous epoch's mean response length
    instead of the length limit.
  - *Keep prompts* keeps the prompts' KV cache, which later samples reuse, ahead of finished
    responses.
- **Expert relocation.** The expert all-to-all of an MoE layer lasts as long as the busiest
  GPU's receive from the other node. After every training step, a plugin in the Megatron trainer
  swaps experts between GPUs to shorten it, predicting each GPU's traffic from the routing that
  the trainer's own router recorded in recent steps. Relocation therefore needs no routing replay
  and leaves rollout unchanged.

Neither part changes the training algorithm. The scheduler changes only when and on which engine
each request runs, never the prompts, the sampling parameters, the policy or the training
batches. We evaluate both on Moonlight-16B-A3B trained with GRPO on GSM8K, on two nodes of four
H100 GPUs, with 256 prompts and 8 samples per prompt in each step and responses of at most 1,024
tokens.

## Layout

```
src/rollout_sched/          the rollout scheduler, its simulator and the step-time model
  sim.py                    discrete-event simulator of SGLang's scheduling on several engines
  perf/step_model.py        time of one SGLang forward step from its batch, the simulator's cost
  cost.py                   step times for the simulator from a fitted step model
  predict.py                length history and the ranking of prompts (Longest first)
  shadow.py, fleet.py       our design on one engine and across data-parallel engines
  study_replicas.py         one rollout step, or every step of a trace, under a config label
  demo.py, demo_figures.py  the simulation demo
  live/                     the live scheduler: Miles rollout function and SGLang plugin
  perf/                     profiling SGLang, fitting the step model, replaying trace steps
src/expert_reloc/           expert relocation, a plugin for Miles' Megatron trainer
recipes/moonlight_gsm8k/    the GRPO recipe in Miles: container, Slurm launch, data, model
configs/models/             HF configs of the modeled models
configs/step_model/         fitted step-time models per GPU, model and TP size
traces/                     the Moonlight length trace, Miles' per-step metrics, H100 profiles
scripts/                    the demo script, sweeps, profiling and GPU job helpers
tests/                      pytest tests
docs/                       the live scheduler, expert relocation and the step-time model
data/                       outputs and large inputs, git-ignored
```

## Setup

Install [uv](https://docs.astral.sh/uv/). Python 3.12 is used, and uv fetches it if needed.

```sh
uv sync          # creates .venv with the package and the dev tools
uv run pytest    # tests that need SGLang, Miles or unpublished data skip
```

The simulator needs only numpy and scipy. Profiling, replaying trace steps on a real engine and
the GPU smoke test need SGLang 0.5.22 and an NVIDIA driver for CUDA 13.0 or newer. Install them
into a venv on a local disk with `UV_PROJECT_ENVIRONMENT=<venv> uv sync --extra engine`.

## Demo 1: the rollout simulation, on CPU

```sh
scripts/demo_sim.sh            # every stage, about 1.5 min with 32 workers, 5 min with 8
scripts/demo_sim.sh --quick    # the ladder at one KV cache size only
scripts/demo_sim.sh headline ladder --workers 8
```

The demo replays all 145 rollout steps of a five-epoch Moonlight run, from
`traces/moonlight-16b-a3b-gsm8k/lengths.csv.gz`, on two simulated SGLang engines of four H100
GPUs each. Its stages are:

| Stage | What it shows |
|---|---|
| `setup` | the trace, the engines, the Baseline and our design |
| `headline` | rollout time of the Baseline and of our design over all steps, per epoch |
| `step` | one rollout step inside the engines, as running requests over time |
| `ladder` | the designs added one by one and each left out, at six KV cache sizes |
| `oracle` | our design given the exact lengths instead of the history |
| `figures` | the figures of the results above as PNG files |
| `check` | the simulator against recorded real-engine replays, skipped because they are not included |

The Baseline is Miles' rollout with SGLang's own scheduling, at most 512 running requests per
engine. With 328k tokens of KV cache per engine, our design takes 0.74 of the Baseline's rollout
time, and 0.71 when given the exact lengths. Next to its own numbers, the demo prints the ones we
reported in our final talk, labeled "slide 11". Results go to `data/demo/`, figures to
`data/demo/figures/`. Set `VENV=<dir>` to use an existing synced environment instead of `.venv`.

## Demo 2: real rollout and training, on GPUs

### The live scheduler on one GPU

The smoke test launches one SGLang engine as Miles launches it, with the scheduler's plugin, on
one GPU with Qwen2.5-1.5B-Instruct. It plays three rollout steps through the live code path, then
one step of Baseline requests, and checks eight properties, among them the arrival barrier, the
admission order by priority, the batched admission and the reservation.

```sh
UV_PROJECT_ENVIRONMENT=<venv> uv sync --extra engine
HF_HOME=<hf cache> <venv>/bin/hf download Qwen/Qwen2.5-1.5B-Instruct
export VENV=<venv> HF_HOME_OVERRIDE=<hf cache>
source scripts/gpu_env.sh    # sets PY, HF_HOME and the CUDA paths
CUDA_VISIBLE_DEVICES=0 "$PY" -m rollout_sched.live.smoke --out-dir data/live_smoke
```

`--dry-run` prints the engine's command and environment without starting it. The test writes
`smoke.json` and the logs to `--out-dir` and exits with status 1 if a check fails.

### GRPO training of Moonlight-16B-A3B on two nodes

The recipe in `recipes/moonlight_gsm8k/` runs GRPO in the Miles container on a Slurm cluster
with two nodes of four H100 GPUs. [docs/reproduce_expert_relocation.md](docs/reproduce_expert_relocation.md)
covers the one-time setup, the allocation and the runs. Our runs bind the Miles and SGLang
sources of a private fork into the container. The guide lists the public commits that the fork
imported, and running on public Miles and SGLang may need small changes to the recipe.

Both parts of SHADOW are opt-in recipe flags, `--rollout-scheduler ours` and `--expert-reloc
ema`. Without them the recipe runs Miles unchanged, which is the default system.
`run_epochs_pair.sh` runs two 3-epoch arms one after the other on one allocation. From
`recipes/moonlight_gsm8k/`, after `source config.sh`:

```sh
alloc=$(sbatch --parsable -p "$GPU_PARTITION" -t 06:00:00 -o "$RUNS_DIR/allocation-%j.log" allocate-2nodes.sbatch)
pair=$(ARMS="default shadow" NAME=epochs-shadow sbatch --parsable -p "$CPU_PARTITION" -c 2 --mem=8G \
    -t 06:30:00 --dependency=after:$alloc+3 -o "$RUNS_DIR/epochs-pair-%j.log" run_epochs_pair.sh $alloc)
sbatch -p "$CPU_PARTITION" -c 1 --mem=1G -t 5 --dependency=afterany:$pair -o /dev/null --wrap "scancel $alloc"
```

The arm `default` is the default system, `shadow` adds both parts, `sched` only the rollout
scheduler and `reloc` only relocation. We ran `default` and `reloc`, about 2 hours each. The
`sched` and `shadow` arms use the live scheduler, which has passed its tests and the one-GPU smoke
test but has not yet run a whole RL run, so start them with a short run as
[docs/live_scheduler.md](docs/live_scheduler.md) describes. The runs land in
`$RUNS_DIR/moonlight-16b-a3b-gsm8k-colocate-epochs-shadow-{default,shadow}/`, each with
`metrics.csv` and its logs, and `python3 compare_epochs.py <run> <run>` compares two of them per
epoch. RL runs are not reproducible step for step, so compare step times only where both arms
reached a similar reward and response length.

To see the flags that `--rollout-scheduler ours` adds without starting anything, run the recipe
in plan mode inside the container. It needs the image, the Miles and SGLang sources and the
prepared data, steps 1 to 4 of the one-time setup:

```sh
bash $PWD/container.sh python $PWD/run_moonlight_16b_a3b_gsm8k_colocate.py --mode plan --num-nodes 2 \
    --rollout-scheduler ours
```

[docs/live_scheduler.md](docs/live_scheduler.md) describes the live scheduler, its logs and how
to check that the plugin acts. [docs/expert_relocation.md](docs/expert_relocation.md) describes
relocation. The trainer-only replay in the reproduction guide measures relocation on identical
data and weights. There, the actor's training time per step falls from 14.8 s to 12.3 s.

## Data

`traces/` holds the data behind the rollout results, so the simulation needs no GPU. It has every
response length of the five-epoch Moonlight run, Miles' logged metrics of each step, and about
900 profiled forward steps of Moonlight on four H100 GPUs. [traces/README.md](traces/README.md)
describes the columns. The fitted step-time models are in `configs/step_model/`, and
[docs/step_model.md](docs/step_model.md) explains the model and how to fit it for another GPU,
model or TP size.

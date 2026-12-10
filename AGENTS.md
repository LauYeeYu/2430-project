# AGENTS.md

SHADOW, a CS 2430 project by Yiyu Liu, Xuanlin Jiang and Kevin He. It has two parts. A rollout
scheduler uses each prompt's response lengths from earlier epochs. Online expert relocation
balances MoE training using the expert loads of recent steps. [README.md](README.md) has the
overview, the setup and both demos. This file adds what someone changing the code needs to know.

## Where things are

- **Simulator.** `src/rollout_sched/sim.py` simulates one rollout step on R SGLang engines with
  SGLang 0.5.22's default scheduling. It models admission under the KV memory budget, the
  reservation per request, the `batch_is_full` latch, retraction, the prefix cache with eviction
  and CUDA-graph limits. Step times come from `cost.py`, which tabulates the fitted step-time
  model of `perf/step_model.py`, loaded from `configs/step_model/<host>[-tp<N>]/<model>.json`.
  `docs/step_model.md` explains the model.
- **Our design.** `predict.History` holds the length history and ranks prompts for Longest
  first. `shadow.py` is the design on one engine and `fleet.py` across data-parallel engines.
  `study_replicas.simulate_step` runs one rollout step under one config label, and
  `study_replicas` over a whole trace.
- **Demo.** `demo.py` and `demo_figures.py`, run by `scripts/demo_sim.sh`.
- **Live scheduler.** `src/rollout_sched/live/` runs the design inside Miles' RL loop. The
  rollout process plans each step with the simulator's own functions (`plan.plan_step`) and tags
  every request's `sampling_params.custom_params`. An SGLang plugin in every scheduler process,
  `engine_patch.py`, applies the tags. The recipe registers it through
  `recipes/moonlight_gsm8k/sglang_plugin/`, and `ROLLOUT_SCHED_PATCH=1` switches it on.
  `live/smoke.py` is the one-GPU smoke test. `docs/live_scheduler.md` has the details.
- **Expert relocation.** `src/expert_reloc/` is installed into Miles' Megatron trainer through
  its custom hooks. `docs/expert_relocation.md` describes it and
  `docs/reproduce_expert_relocation.md` reruns the experiment.
- **Recipe.** `recipes/moonlight_gsm8k/` runs GRPO on Moonlight-16B-A3B with GSM8K in the Miles
  container on Slurm. `run_moonlight_16b_a3b_gsm8k_colocate.py` holds every training argument.
- **Real-engine tools.** `perf/bench_sglang.py` and `perf/engine_run.py` profile SGLang,
  `perf/analyze.py` and `perf/report.py` fit the step model, and `perf/replay_run.py` replays
  steps of a trace through a real engine under a config label. The scripts in `scripts/` run
  them on GPUs.
- **Other studies.** `study.py`, `study_settings.py`, `study_kv.py`, `study_bounds.py` and
  `bound.py` run one-engine studies over any length trace and an ILP lower bound on a step's
  makespan. The trace they were developed on, Qwen3-8B on GSM8K, is not included.

## Terms

- A **rollout step** is the rollout of one training step: 256 prompts with 8 samples each in the
  Moonlight runs. A **forward step** is one engine iteration, a prefill or a decode.
- The **Baseline**, or the default system, is Miles' rollout with SGLang's own scheduling. Its
  config label is `default/clip=stock/graphs=all/running=512`.
- **Our design** on each engine is
  `fleet/split=dataset/cap=512/rank=1/unranked=1/gate=shadow/clip=emean/keep=1`. The code
  numbers its parts as Designs 1–7:

  | Design | Name | Label key |
  |---|---|---|
  | 1 | Longest first | `rank=1`, `score=max_all` |
  | 2 | A cap on running requests, picked by replaying the previous epoch | `cap=<n or all>` |
  | 3 | Batched admission | `gate=shadow`, `floor=<n or auto>` |
  | 4 | Mean-length reservation | `clip=emean` |
  | 5 | Decode CUDA graphs up to 1,024 requests | `graphs=all` |
  | 6 | Keep prompts | `keep=1` |
  | 7 | Placing the top-ranked prompts on their own engines | `split=deal`, `light=<k>` |

  The evaluated design fixes the cap at 512 and leaves out Design 7. The README and the demo
  name the parts instead of numbering them.
- `study_replicas`' docstring defines the label grammar and names the fleet label that equals
  the Baseline, `fleet/split=dataset/cap=512/rank=0/unranked=1/gate=sglang/clip=stock/keep=0`.

## Rules

- Scheduling may change only the order, start time and engine of requests. Prompts, sampling
  parameters, the policy and the training batches stay identical, so training stays on-policy.
- Both parts are opt-in in the recipe. With `--rollout-scheduler default` and no
  `--expert-reloc`, the recipe's command and environment must stay byte for byte as they were.
  `tests/test_live_miles.py` checks this for the scheduler.
- The design takes every number from earlier epochs, so it stays online and has no constants
  tuned to one trace. The only fixed constants are Batched admission's batch, 64 or an eighth of
  what an empty engine admits if that is fewer, and the candidate caps. A new design must follow
  the same rule.
- SGLang without mixed chunks pauses every running request for each prefill, so requests must be
  admitted in batches, never one per freed slot. Batched admission re-checks every iteration and
  must not copy SGLang's `batch_is_full` latch.
- Check every gain per epoch against the Baseline. Epoch 1 has no history and behaves
  differently from later epochs.
- Schedulers in the simulator see only predictions and observed progress, never true lengths,
  which only the simulated engine reads. The exception is the oracle runs, which measure what
  exact lengths would add.
- A shell script that a running job executes must not be edited, because bash reads scripts
  incrementally. Copy it instead.

## Development

- Python 3.12 with uv: `uv sync`, `uv run pytest`, `uv run ruff check`. Keep new code in
  `src/rollout_sched/` within 100 characters per line. Ruff does not enforce it, and the recipe
  and `src/expert_reloc/` use up to 120.
- `data/` is git-ignored and holds outputs, profiles and large inputs. `traces/` holds small
  tracked copies of the Moonlight data. Code that reads `data/length_study_moonlight_e5/` falls
  back to `traces/moonlight-16b-a3b-gsm8k/lengths.csv.gz`, as `demo.study_dir` does.
- The SGLang stack is the optional `engine` extra. Install it into a venv on a local disk.
  `scripts/gpu_env.sh` sets `PY`, `HF_HOME` and the CUDA paths for GPU jobs from `VENV` and
  `HF_HOME_OVERRIDE`, and `scripts/run_on_idle_gpu.sh` runs a job on an idle GPU from a list.
- Profile a GPU only while no other process uses it, or the timings are useless.
- Tests that need Miles, SGLang or data outside the repository skip when it is missing.

# The live scheduler, our design in the RL loop

The live scheduler runs SHADOW's rollout scheduler inside the Moonlight RL run in Miles, so that a
run can compare it with the Baseline, Miles as it is. Its tests pass and the GPU smoke test below
passes on one GPU. It has not yet run in a full RL run on two 4-GPU nodes.

It runs our design,
`fleet/split=dataset/cap=512/rank=1/unranked=1/gate=shadow/clip=emean/keep=1`. On each SGLang
engine that is Longest first, Batched admission, Mean-length reservation and Keep prompts
(Designs 1, 3, 4 and 6), with the cap fixed at 512 instead of Design 2's pick per epoch and decode
CUDA graphs up to the cap (Design 5). The step's prompt groups are split into contiguous blocks,
one per engine. Design 7, which places prompts across engines, is not run live. The recipe also
accepts the fleet labels of the simulation demo's ablations, `LADDER` after its Baseline row and
`LEAVE_OUT` in `src/rollout_sched/demo.py`. The Baseline itself is `--rollout-scheduler default`.

Scheduling changes only the order, start time and engine of requests. Prompts, sampling
parameters, the training batch and the policy stay as in the Baseline, and with the switch off
the Baseline's command and environment are byte for byte the same as before.

## One rollout step

Two pieces share the work. The rollout function runs in Miles' rollout process and plans each
step. A plugin inside every SGLang scheduler process acts on what each request carries in
`sampling_params.custom_params`. The plugin leaves a request without those keys to SGLang, but
the engine's own launch flags still apply to it (see refills below).

1. `LiveRolloutFn` takes the step's 256 prompt groups from Miles' data source.
2. Before every step it reads each engine's `GET /server_info` and stops the run unless the
   plugin is installed and the engine was launched with the settings the label needs: priority
   scheduling with larger values first (`schedule_low_priority_values_first` off), no priority
   preemption, the cap, and priority eviction under keep=1. Otherwise the run would quietly be
   the Baseline.
3. `plan_step` ranks the prompts from the length history, places the groups in blocks, and
   gives every sample its engine and its `custom_params`: `priority`, `floor`, `reserve`, `step`
   and `step_n`. It calls the simulator's own functions, so the plan is the one the simulator
   and the replay ran. The run stops if an engine's decode CUDA graphs, from SGLang's resolved
   `cuda_graph_config`, do not cover every batch it can run in the step.
4. Under keep=1, each engine gets one request that prefills its prompts, generating nothing,
   at priority 2^30. The step waits for it.
5. Miles' own step then runs on the planned batch. Our generate function sends each sample
   straight to its engine's `/generate`, bypassing the router, with Miles' payload plus the
   sample's `custom_params`.
6. The engine holds the step until all of its requests have arrived, 10 s at most, then admits
   them by priority, in batches, with the planned reservation.
7. After the step the rollout function records every response length in the history, logs the
   step and re-checks the engines. From each engine's plugin counters it then checks that the
   step's tagged requests reached the engine. An engine that saw none of them, or whose
   reservation is not the plan's, stops the run, because those requests ran as SGLang's default,
   for example after a Miles fork dropped `custom_params` from the payload. A count off the plan,
   from a lost or retried request, and a step that the barrier did not release exactly once only
   log a warning.

## Design parts and the mechanisms behind them

| Design part | Rollout process | SGLang engine |
|---|---|---|
| Longest first (Design 1) | Prompts ranked by their longest response relative to the mean of the step it ran in, over their earlier epochs after the first, or over epoch 1 while it is the only one (`LiveHistory.suspicion`, score `max_all`); priorities n..1 per engine in admission order; `check_engine` requires `schedule_low_priority_values_first` off | Plugin copies `priority` to the request; `--enable-priority-scheduling` serves larger values first, `--disable-priority-preemption` |
| The cap (Design 2) | Fixed at 512 for the whole run, as in our evaluation; `check_engine` requires it | `--max-running-requests 512` |
| Batched admission (Design 3) | `floor` per engine from `shadow.group_floor`, with the engine's own KV pool and the batch's mean prompt length: 64 on the run's pools | Plugin's gate (`replay_patch.GatedAdder`): fresh requests wait until min(floor, waiting) of them fit, asked again every iteration, never latching `batch_is_full` |
| Mean-length reservation (Design 4) | `reserve` = the previous epoch's mean response length, in epoch 1 the mean of finished steps, 4,096 before the first one ends | Plugin sets SGLang's reservation per new request to `reserve` when a request carries a new value |
| CUDA graphs (Design 5) | Checked before every step: decode graphs up to the cap or the engine's requests in the step, whichever is smaller | `--cuda-graph-max-bs-decode 512`, every batch the cap allows |
| Keep prompts (Design 6) | One prefill request per engine with the step's prompts at priority 2^30, awaited before any sample | `--radix-eviction-policy priority`: outputs are evicted before prompts |
| Placement, split=dataset | Groups in contiguous blocks of Miles' batch order, one block per engine, engines in sorted URL order | Requests sent to the engine's own URL, not through the router |
| Arrival barrier, live only | `step` tag and `step_n`, the step's requests on that engine | An idle engine holds a tagged step until all `step_n` requests have arrived, or 10 s after the first |

The arrival barrier has no counterpart in the simulator. The replay sent a step as one
`generate` call, so the engine saw it whole. Miles sends every sample as its own HTTP request, and
without the barrier an idle engine would start the first arrivals before the higher-ranked
requests are in. A step is held once. Late requests after a timeout are admitted as they come,
and the timeout is logged.

## Turning it on

The recipe's switch is `--rollout-scheduler`. With `default`, nothing changes. With `ours`, or a
fleet label that `rollout_sched.live.plan.check_label` accepts, the recipe adds our flags and
environment. To see them without starting anything, run the recipe in plan mode inside the
container, from `recipes/moonlight_gsm8k/` after the one-time setup of
[reproduce_expert_relocation.md](reproduce_expert_relocation.md):

```bash
bash $PWD/container.sh python $PWD/run_moonlight_16b_a3b_gsm8k_colocate.py --mode plan --num-nodes 2 \
    --rollout-scheduler ours
```

A training run passes the switch through the Slurm launcher, which hands unknown flags to the
recipe:

```bash
python recipes/moonlight_gsm8k/launch_slurm.py --job-id <allocation> --mode train \
    --rollout-scheduler ours <the run's other recipe flags>
```

The switch adds these Miles flags in a block `rollout_scheduler`:

```
--rollout-function-path rollout_sched.live.miles_rollout.LiveRolloutFn
--custom-generate-function-path rollout_sched.live.miles_rollout.generate
--sglang-server-concurrency 2048
--sglang-enable-priority-scheduling --sglang-disable-priority-preemption
--sglang-max-running-requests 512 --sglang-cuda-graph-max-bs-decode 512
--sglang-radix-eviction-policy priority
```

It also adds this environment for every Ray actor, and so for every engine:

- `PYTHONPATH` gains the repository's `src/` and `recipes/moonlight_gsm8k/sglang_plugin`. The
  second holds a dist-info directory that registers the plugin with SGLang, so no pip install is
  needed.
- `ROLLOUT_SCHED_PATCH=1` switches the plugin on.
- `ROLLOUT_SCHED_EVENTS_DIR`, `ROLLOUT_SCHED_LABEL` and `ROLLOUT_SCHED_LOG_DIR` point into
  `<output>/rollout_sched/`.
- `ROLLOUT_SCHED_GENERATE` is `record_routing.generate` under `--record-routing`, so that our
  generate function calls the recipe's routing recorder, and empty otherwise, which means Miles'
  `single_turn`. It is always set, so that a value left in the launch shell, which
  `container.sh` passes on, cannot select a generate function the run did not ask for. The
  rollout function resolves it when Miles builds it, so a bad value stops the launch instead of
  failing every request, which Miles would skip and replace without end.

`SGLANG_PLUGINS` stays unset. SGLang loads every plugin it finds while the variable is unset or
empty, and only the listed ones once it is set, so setting it to `rollout_sched` would drop the
other plugins that the Baseline loads. If the container sets it, the recipe appends
`,rollout_sched`. Any other `ROLLOUT_SCHED_*` variable of the launch host is passed through
`container.sh`, for example `ROLLOUT_SCHED_ARRIVAL_TIMEOUT=<seconds>` for the barrier.

The live scheduler refuses the Miles settings under which a step would not be the planned
batch: `--partial-rollout`, an over-sampling batch size other than the rollout batch size, and
`--rollout-submission-granularity sample`, which pulls a second batch once any 8 samples finish.
It also refuses `--use-fault-tolerance`, which takes a failed engine out of the router while our
requests go to each engine directly, and, under keep=1, `--namespaced-radix-cache`, which gives
every sample a cache key that the prefilled prompts lack. The recipe sets none of them. A resumed
run needs a checkpoint that was saved with the switch on, because
the length history is stored in each checkpoint's rollout state. Without it the run would restart
at epoch 1 with no ranking, so loading such a checkpoint raises an error.

## Logs, and checking that the plugin acts

Everything goes to `<output>/rollout_sched/`:

- `steps.jsonl` has one line per step: the plan's summary, with the step tag, epoch,
  reservation, floor per engine, cap, groups and requests per engine, how many prompts were
  ranked and the top 8 prompts. It also has the prefill and rollout wall times, the groups Miles
  pulled after the planned batch, the mean length, Miles' epoch as `dataset_epoch`, and each
  engine's plugin counters. Under `in_step`, each engine also has its planned requests and what
  changed in the step: `tagged` requests that arrived, `steps` the barrier released and
  `arrival_timeouts`. A step that stopped the run has its reasons under `errors`.
- `history.json` is a copy of the length history. The run reads the checkpoint's copy, never
  this one.
- `engines/engine_<host>_<port>_dp0_tp0.jsonl` holds TP rank 0's events: `install`, `config` at
  the first idle, `reserve` when the reservation changes, `arrival` when the barrier releases a
  step, `start` with the requests waiting when an idle engine starts, `retract`, and `idle` with
  the counters. A failed write, such as a full disk or quota, turns the events off with a
  warning and `events_error` in the plugin's status, because an exception in SGLang's scheduler
  loop would kill the engine.

The plugin is active when all of the following hold:

- `curl -s http://<engine>/server_info` shows `internal_states[0].rollout_sched.installed` as
  true. A missing key means stock SGLang. The rollout function makes this check itself before
  and after every step, and stops the run if it fails.
- Every TP rank of every engine logs a line that starts with `rollout_sched: scheduler patched`
  and names the SGLang version and the TP rank, four lines per engine at TP4. The status above
  comes from rank 0 only, so these lines are the only evidence for the other ranks.
- The rollout process logs `rollout_sched: live scheduler <label>, log <dir>` once.
- In `steps.jsonl`, `refill_groups` is 0, `epoch` equals `dataset_epoch`, and each engine's
  `in_step` shows `tagged` equal to `planned`, `steps` 1 and `arrival_timeouts` 0. A warning in
  the log reports each of these when it fails.

## Verification

These tests run without a GPU:

| Tests | What they check |
|---|---|
| `tests/test_live_plan.py`, 9 | The history and the plan against the simulator. On the Moonlight trace of 5 epochs and 145 steps in `traces/`, the scores, epochs and reservations equal `History.suspicion` and `clip_for("emean")` at every step, the scores bit for bit. Each engine's requests, priorities, floors, cap, step size, reservation and prefilled prompts equal `perf.replay_run`'s with two replicas, for Ours at every step and for the 8 ablations at each epoch's first and last steps, with pools of 656k and 60k tokens. |
| `tests/test_live_engine.py`, 12 | The plugin on SGLang 0.5.22's own classes with a fake engine: the switch, untagged requests left alone, priority and reservation, the barrier with its timeout, the tagged-request count, the events and a failed write to them, the `/server_info` status, the TP ranks' agreement in two processes, and discovery through SGLang's plugin loader. SGLang's own queue ordering, set up from the launch flags as SGLang parses them, admits a planned step in the plan's order, after the prompt prefill and before an untagged request. |
| `tests/test_live_miles.py`, 15 | The rollout side with fake HTTP whose engines count tags as the plugin does. Six tests need Miles and run real Miles code at public 863ec92c28, whole steps included. An untagged request is byte for byte the Baseline's, and so is the smoke test's payload. A tagged one differs only by `custom_params` and its URL. The engine checks, the decode-graph check, and the check after each step: a payload path that drops `custom_params` stops the run at its first step. The Miles settings the live scheduler refuses, and a bad or stale `ROLLOUT_SCHED_GENERATE`. The recipe switch adds the flags above, and Miles parses them. |
| `tests/test_live_smoke.py`, 13 | The smoke test's server command and environment, as SGLang's parser reads them, and each of its checks on made-up runs. |

```bash
# in the venv with the engine extra: most tests of the plugin and the smoke test need SGLang
UV_PROJECT_ENVIRONMENT=<venv> uv run pytest tests/test_live_plan.py tests/test_live_engine.py \
    tests/test_live_miles.py tests/test_live_smoke.py
# the six Miles tests skip unless Miles and its dependencies are importable, e.g.
CUDA_VISIBLE_DEVICES= PYTHONPATH=<Miles checkout>:<Miles' dependencies> \
    uv run pytest tests/test_live_miles.py
```

The GPU smoke test, `python -m rollout_sched.live.smoke`, comes before a real run. It launches one engine
as Miles launches it, with the switch on, on one GPU with a small model, by default
Qwen2.5-1.5B-Instruct, and a KV pool of 6,144 tokens. An empty engine then admits about 11 of a
step's 64 requests at SGLang's stock reservation and about 30 at a reservation of 150 tokens, so
every step takes several prefills. At 12,288 tokens steps 1 and 2 fit at once and the gate never
holds for memory. It plays three steps of 64 requests through the live code path, two
of epoch 1 and the first of epoch 2. Each step goes out lowest priority first, so the engine
admits it in priority order only if the barrier holds it until it is whole. Then it sends one
step of Baseline requests. It checks that the plugin is installed, that the barrier
released each step with all of it waiting, that SGLang's reservation followed the plan, that the
gate held for memory at least once, that first tokens came in priority order over several
prefills, that every sample found its prompt in the cache, that epoch 2 was ranked, and that the
Baseline requests left the plugin's state alone, none counted as tagged, and were not held for
arrivals. They run on an engine launched for our design, so SGLang still gives them its lowest
priority and the last step's reservation.

```bash
export VENV=<venv with the engine extra> HF_HOME_OVERRIDE=<HF cache with the model>
source scripts/gpu_env.sh
CUDA_VISIBLE_DEVICES=0 "$PY" -m rollout_sched.live.smoke --out-dir data/live_smoke
# --dry-run prints the server command and environment and starts nothing;
# --offload also releases and resumes the KV cache and CUDA graphs between steps, as Miles does
```

It writes `smoke.json`, `server.log` and the `rollout_sched/` directory of a live run to
`--out-dir`, and exits with status 1 if a check fails.

On one RTX PRO 6000 it passed all eight checks, with and without `--offload`. The barrier held
each step until all 64 requests arrived, in about 0.3 s. The steps took 34, 6 and 9 prefills with
no request admitted ahead of a higher priority, the gate held for memory 4 times, and no sample
prefilled its prompt again. If SGLang's JIT kernels fail to build, see the notes in
`scripts/gpu_env.sh`.

Before a long run, a short run at TP4 should confirm the four `scheduler patched` lines per
engine, one step released by the barrier, and one step forced to time out with a small
`ROLLOUT_SCHED_ARRIVAL_TIMEOUT`.

## Differences from the simulator and the replay

- **Dataset order is Miles' batch order.** Miles shuffles the dataset each epoch, and the
  blocks and the order of epoch 1, where every prompt ties, follow that shuffle. The simulator
  and the replay sorted prompts by key, the sha1 of the text. Both orders are unrelated to
  length, so the difference should show only as noise between runs.
- **The cache is flushed after every step.** Under `--offload-rollout-level kv_cache` Miles
  flushes each engine's cache and releases its KV memory after every rollout. Keep prompts
  therefore acts only within a step. The prompt prefill still matches the simulator's start,
  every prompt cached.
- **The Baseline runs about 512 requests per engine because of Miles' client.** The client
  lets 1,024 requests be in flight, its default `--sglang-server-concurrency` of 512 times 2
  engines, and the router spreads them, so about 512 run on each engine. SGLang's own limit is
  unset in the run. The simulator's Baseline, `running=512`, models this. Ours raises the client
  limit to the whole step of 2,048 and sends each request to its engine, so it has twice the
  Baseline's requests in flight.
- **Requests arrive one by one.** The replay sent a step as one call. The barrier makes up for
  it, and its waiting time, logged in each `arrival` event, is not in the simulator.
- **The cap is fixed.** Design 2 picks the cap each epoch by replaying the previous one. Live,
  the cap is an engine launch setting, so the run keeps 512 in every epoch, epoch 1 included,
  as our evaluation does.
- **The floor uses the batch's mean prompt length,** 89 tokens on Moonlight, as the simulator
  does. The replay used 100, the length of its stand-in prompts. On pools of 656k tokens the
  floor is 64 either way.
- **Ablations with keep=0 prefill no prompts.** The simulator and the replay prefill every
  step's prompts under every config. Live keep=0 runs and the Baseline compute a prompt once for
  each of its samples admitted in the same prefill, so they will not match their simulated times
  exactly.
- **Refilled groups run untagged, last.** When Miles replaces a dropped group, the new group
  goes through the router, as in the Baseline, and is counted in `refill_groups`. On our engines
  that is not the Baseline's treatment. SGLang gives a request without a priority its lowest one,
  `-sys.maxsize - 1`, so the refill runs after every tagged request of the step on its engine.
  First come, first served would also run it behind the step, since it arrives last. Under
  keep=1 its cache is evicted first, it reserves the step's reservation, and its prompt is not
  prefilled. The simulator has no refills, so a refill makes the step differ from the simulated
  one. The recipe's settings drop no groups; a group is dropped only by a dynamic-sampling filter
  or when one of its requests fails.

## Risks

- **The SGLang and Miles that run are a fork.** `container.sh` binds
  `$EFFICIENT_RL/third_party/{miles,sglang}` into the container. The live scheduler was checked
  against public Miles 863ec92c28, the `sglang-miles` branch at fe239a1411, SGLang 0.5.22 and
  public SGLang main at 888fd08012. The assumptions most exposed are that SGLang runs plugins
  first in every scheduler process, the names of the scheduler methods the plugin wraps, the
  reservation as a module global, and that Miles' `InferenceRolloutFn` pulls one batch of
  `--rollout-batch-size` groups per step.
- **Tensor parallelism is untested on GPUs.** The smoke test runs one GPU. The TP ranks agree on
  the barrier's timeout through an all-reduce that was tested only in two CPU processes. If one
  rank fails to install the plugin, the ranks build different batches and the engine hangs
  instead of running the Baseline.
- **Client retries can confuse the barrier.** Miles retries a failed request up to 60 times. A
  retried tagged request is counted twice and can release a step early, and a lost one makes the
  engine wait for the timeout. Both show as a warning, `tagged` differing from `planned`.
- **One Ray actor holds 2,048 connections.** Its file-descriptor limit has not been checked.
- **The checks are strict.** If SGLang lowers the running limit below 512 for memory, an engine
  restarts without the plugin, or an engine sees none of its step's tagged requests, the run stops
  at the next check. An SGLang whose `/server_info` lacks the resolved `cuda_graph_config` counts
  as having no decode graphs and stops the run too. The fork used for our runs has it.
- **scipy must be in the image.** The planner needs it. SGLang depends on it, so the image
  should have it, but that is unverified.

## Code

- `src/rollout_sched/live/protocol.py`: the `custom_params` keys, the prompt priority and the
  plugin's environment variables, shared by both sides.
- `history.py`: `LiveHistory`, the length history built from finished steps.
- `plan.py`: `check_label` and `plan_step`.
- `rollout.py`: `LiveRollout`, the work before and after each step, free of Miles.
- `miles_rollout.py`: `LiveRolloutFn` and `generate`, the Miles glue.
- `engine_patch.py`: the SGLang plugin. It shares the gate with the replay through
  `perf/replay_patch.py`.
- `smoke.py`: the GPU smoke test.
- `recipes/moonlight_gsm8k/sglang_plugin/`: the dist-info that registers the plugin.

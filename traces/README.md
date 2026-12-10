# Traces

Small copies of the data behind the Moonlight results, kept in git so that the results can be
plotted and simulated without the original runs. `build.py` rebuilds every file.

## moonlight-16b-a3b-gsm8k

Moonlight-16B-A3B trained with GRPO on GSM8K in Miles: our run
`moonlight-16b-a3b-gsm8k-colocate-epochs-v2-reloc` for epochs 1–3, rollout ids 0–86, and its
continuation `…-v2-reloc-cont` for epochs 4–5, ids 87–144, which resumed from the checkpoint
after step 86. Each training step rolls out 256 prompts with 8 samples each, 2,048 responses of at
most 1,024 tokens, at temperature 1. The training set has 7,424 prompts, so an epoch is 29
steps and every prompt appears once per epoch. Two SGLang engines ran the rollout, each on 4
H100 GPUs with TP4 and EP4, colocated with training, `mem_fraction_static` 0.42. The full
arguments are in `recipe.json` and `recipe_cont.json`.

| epoch | steps | mean length | median length | at 1,024 tokens | reward | Miles' rollout time per step |
|---|---|---:|---:|---:|---:|---:|
| 1 | 0–28 | 410 | 264 | 17.3% | 0.52 | 49.0 s |
| 2 | 29–57 | 229 | 214 | 0.16% | 0.93 | 47.1 s |
| 3 | 58–86 | 237 | 225 | 0.05% | 0.96 | 47.4 s |
| 4 | 87–115 | 228 | 216 | 0.03% | 0.96 | 47.0 s |
| 5 | 116–144 | 193 | 182 | 0.05% | 0.97 | 46.0 s |

### lengths.csv.gz: one row per response (296,960 rows)

The length trajectory. Unzipped, it is identical to `data/length_study_moonlight_e5/lengths.csv`,
so after `gunzip -k lengths.csv.gz` this directory works as a length study for `rollout_sched`.

| column | meaning |
|---|---|
| `prompt_id` | first 12 hex digits of the SHA-1 of the prompt as sent, chat template included. |
| `epoch` | 1–5, the number of times the prompt has been seen so far |
| `rollout_id` | training step, 0–144 |
| `sample` | 0–7, the sample's index among its prompt's 8 in that step |
| `length` | response tokens |
| `truncated` | 1 if the response stopped at the 1,024-token limit |
| `reward` | 1 if the answer is correct (Miles' math reward), else 0 |
| `status` | Miles' sample status, `completed` or `truncated` |
| `prompt_len` | prompt tokens, chat template included |

Rows are ordered by step, and within a step by prompt in the order of Miles' rollout dump.

### prompts.csv.gz: one row per prompt (7,424 rows)

| column | meaning |
|---|---|
| `prompt_id` | as in `lengths.csv.gz` |
| `first_rollout_id` | the prompt's step in epoch 1 |
| `prompt_len` | prompt tokens, chat template included |
| `label` | reference answer |
| `question` | GSM8K question, without the chat template and without the instruction every prompt ends with, "Solve this problem step by step. Put the final numeric answer in \boxed{}." |

### steps.csv: one row per training step (145 rows)

Miles' logged scalars, one column per TensorBoard tag, plus `epoch` and `wall_time`, the Unix
time of logging. The useful ones are `perf/rollout_time`, `perf/step_time`,
`perf/train_time`, `perf/update_weights_time`, `rollout/response_len/{mean,median,max}`,
`rollout/truncated_ratio` and `rollout/raw_reward`. Step 87 is the first after the restart.
These times come from the run's own engines, which used EP4 and offloaded their KV cache during
training. The rollout time stays near 47 s per step in every epoch, although the responses
shorten after epoch 1. The simulator models TP4 without EP, so its times are not comparable
with these.

### h100_step_times.csv: profiled forward steps (933 rows)

Single SGLang forward steps of Moonlight, measured by `perf/bench_sglang.py` with SGLang 0.5.22
on one 4-H100 node of FASRC's Kempner cluster, TP4 without EP. Each row carries the step-time
model's prediction. The model, `src/rollout_sched/perf/step_model.py` with all optional terms,
is fitted on the rows with `heldout` = 0, a random 70%. On the held-out rows its median error is
3.2% and its 90th percentile 8.1%.

| column | meaning |
|---|---|
| `set` | `main`, `probe`, `sharing`, `denseR`: SGLang's default CUDA graphs (decode up to 512 requests). `bigdecode`: graphs up to 1,024, decode steps of 64–1,024 requests. |
| `tag` | case family in `bench_sglang.py`, e.g. `decode_uniform`, `mixed_random`, `prefill_multi` |
| `mode` | `decode`, or `extend` for prefill and mixed steps |
| `requests` | requests in the step |
| `cached_tokens` | tokens already in the KV cache, summed over requests. For decode this is the mean context during the measured steps. |
| `new_tokens` | tokens computed in this step, summed over requests (1 per decode request) |
| `graph` | 1 if the step ran as a CUDA graph |
| `measured_ms` | GPU time of forward pass and sampling |
| `predicted_ms` | the step model's prediction |
| `heldout` | 1 if the row was not used to fit the model |

Throughput against batch size: rows with `set == "bigdecode"`, `requests / measured_ms`.

### Example

```python
import pandas as pd

d = "traces/moonlight-16b-a3b-gsm8k/"
L = pd.read_csv(d + "lengths.csv.gz")
per_prompt = L.groupby(["prompt_id", "epoch"]).length.agg(["mean", "max"]).unstack()
per_prompt["mean"].corr(method="spearman")  # epoch-to-epoch rank correlation of mean length
S = pd.read_csv(d + "steps.csv")            # S.plot(x="rollout_id", y="perf/rollout_time")
T = pd.read_csv(d + "h100_step_times.csv")
```

## Not kept here

- Miles' raw rollout dumps, `rollout_data/<rollout_id>.pt` under
  `/n/holylabs/LABS/yu_lab/Lab/xjiang/runs/<run>/` on FASRC. They hold 1.3 GB of token ids,
  response text and per-token log-probs.
- The other RL runs, Moonlight v2-default, which diverged, Qwen3-8B-Base and Qwen3-30B-A3B-Base.
- Simulation results, which the simulation demo, `scripts/demo_sim.sh`, regenerates from this
  trace.

## Rebuilding

Rebuilding needs the original Miles run directories, which are not public. From the repo root
with the project venv: `python traces/build.py --runs <dir with both runs>`. It reads both runs,
`data/length_study_moonlight_e5/lengths.csv` and the Moonlight profiles in
`data/profiles/fasrc-h100-tp4` and `data/profiles/fasrc-h100-g1024-tp4`. The output is
byte-identical across rebuilds.

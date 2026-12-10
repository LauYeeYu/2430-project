# Step-time model

`src/rollout_sched/perf/step_model.py` predicts how long one SGLang forward step
takes from the step's batch composition. It is the cost function of the rollout
simulator: a rollout's time is the sum of its step times plus scheduler
overheads.

A step is a list of requests, each with `prefix` cached tokens and `extend` new
tokens computed this step (decode: `extend = 1`; prefill and chunked prefill:
`extend > 1`; a MIXED step has both). This generalizes a step time
`tau(B, K)` of batch size B and KV size K: these two alone cannot describe prefill or mixed
steps, and even for decode the attention kernel's scheduling and prefix sharing
between GRPO samples matter (below).

```python
from rollout_sched.perf.step_model import Step, load
from rollout_sched.perf.model_spec import ModelSpec

model, eng, overhead = load("configs/step_model/h200b/Qwen3-8B.json")
spec = ModelSpec.from_hf_config("configs/models/Qwen3-8B")
t = model.predict(spec, eng, Step.decode([4096] * 64))  # seconds, isolated GPU time
# inside the engine, multiply by overhead["scale_decode" | "scale_prefill" | "scale_mixed"]
```

Samples of one prompt can be marked with `Step(..., group=..., shared=...)`
(shared prompt tokens per request) so prefix sharing is accounted for.

How to profile a new (GPU, model, TP size): [Reproducing](#reproducing).

## What it counts

**Core (13 constants per GPU and model):**

| term | work | notes |
|---|---|---|
| dense GEMMs | FLOPs and bytes (weights + activations) on the new tokens | tokens padded to SGLang's CUDA-graph bucket; smooth roofline `smax(FLOPs/F, bytes/B)` per GEMM |
| LM head | one row per request | only the last token's logits are computed |
| attention | causal FLOPs `4 n_q d Σ_i [q_i c_i + q_i(q_i+1)/2]`, KV bytes `Σ_i (c_i + q_i)` | smooth roofline + per-request cost |
| element-wise | activation bytes | norms, RoPE, SiLU, KV writes |
| kernel latency | per layer | dominates small models (~45 µs/layer for 1.5B on H200) |
| CPU launch | per layer, eager and breakable-graph steps | overlaps GPU work: `smax(GPU, launch)` |

**Optional terms** (`analyze --options`), each 1-2 constants:

| option | effect | when it matters |
|---|---|---|
| `prefix_sharing` | samples of one prompt share its KV pages; re-reads mostly hit L2 | GRPO always; up to 30% of decode time with long prompts; the biggest single improvement on every GPU |
| `decode_waves` | each (request, KV head, KV split) is one CTA that streams its KV alone on an SM; decode takes at least the most loaded SM's stream. Splits follow the backend: FlashAttention-3 splits every request dynamically from the padded batch; FlashInfer splits only when the batch does not fill the grid | H200: uniform contexts quantize in CTA waves (R = 33 vs 34 differs by 20%). RTX PRO 6000: a long request among many short ones streams serially (2x step time) |
| `mixed_straggler` | with a prefill chunk in the batch, splitting stops; a long decode row streams serially | MIXED steps with long decode rows |

**Tensor parallelism** (2 more constants, fitted only when TP > 1): each rank
does 1/TP of the GEMM, attention and LM-head work (heads, MLP columns and
vocabulary are split; KV heads are replicated when there are fewer than TP),
and every step pays for its collectives: an all-reduce after attention and
after the MLP in every layer, one after the embedding, and an all-gather of the
logits, as `calls x t_comm + bus bytes / B_comm`. All other constants are
fitted per TP size too. On H200 with TP = 2 (Qwen3-8B), the fit gives 116 GB/s
bus bandwidth, and the NVLink between a pair of H200s carries about 150 GB/s
each way. The latency per collective is not well determined, because it trades
off against the per-layer overhead. Adding the graph-1,024 profiles moved it
from 5.5 to 1.8 µs. Real rollouts land within 2.0% of measured wall time
without calibration.

The fitted per-CTA streaming cost of `decode_waves` comes out at 11.1-11.5 ns
per token-head for all three models on H200, fitted independently, which is a
good sign the term describes the hardware rather than curve-fits.

**Engine overheads and calibration** (`perf/validate_engine.py`), measured from
traced engine runs: GPU idle per step kind (scheduler work the overlap scheduler
cannot hide; ~20 µs for CUDA-graph decode), eager-decode CPU time per layer,
head/tail of a run, and optionally multipliers on GPU time for decode, prefill
and MIXED steps. Real rollouts run a few % slower than the isolated
microbenchmarks the model is fitted on:

- under sustained load the GPU sits at its power cap (H200 at ~690 W runs at
  ~1650 MHz instead of 1980 MHz);
- the engine runs MIXED steps 3-10% slower than the same batch replayed in
  isolation (the step model matches the replay within ~1%), likely because
  the overlap scheduler's prefill bookkeeping runs on the GPU alongside.

The multipliers (`scale_*`, typically 1.01-1.06) are measured once per GPU and
model from two calibration workloads (`grpo512` and `mixed2`).

## Mixture of experts and latent attention

The RL model, Moonlight-16B-A3B, has the DeepSeek-V3 architecture: 27 layers,
the first one dense and the others with 64 routed experts, 6 active per token,
plus 2 shared experts, and multi-head latent attention, MLA. `ModelSpec` reads
these numbers from the HF config. A dense model gives the same predictions as
before, bit for bit.

- **Routed experts** add 2 constants, `F_moe` and `B_moe`, in a roofline with
  the GEMMs' exponent. FLOPs count the 6 experts of every real token, not of
  CUDA-graph padding. Bytes count the weights of the experts a step touches,
  `E (1 - (1 - k/E)^T)` per layer in expectation for T tokens routed uniformly,
  with E = 64 and k = 6, plus each routed row's activations. One token reads 6
  experts and 64 tokens read nearly all of them. Shared experts, the router and
  the dense first layer are ordinary GEMMs. Without expert parallelism, tensor
  parallelism splits every expert's width like a dense MLP.
- **MLA** caches a latent of 512 values and a RoPE key of 64 per token and
  layer, 31,104 bytes per token on every TP rank, as SGLang's log reports:
  24.92 GiB for 860,314 tokens. Decode and CUDA-graph extends run it absorbed.
  Every query head attends to the latent, `2 n_q (2 x 512 + 64)` FLOPs per
  query-key pair, and all heads share one KV head, which sets the decode CTAs
  of `decode_waves`. SGLang 0.5.22 runs an eager extend with no cached prefix,
  or with at least 8,192 cached tokens in the batch, as plain multi-head
  attention instead. It first expands the latent of every attended token into
  per-head keys and values (`mla_runs_mha`).

Held-out profile steps, median / p90 absolute error, against the same profiles
fitted as if the model were dense:

| setup | steps | dense | MoE + MLA | CUDA-graph decode, B 257-1,024, context ≤ 1,100 |
|---|---|---|---|---|
| h200a-tp4 | 1,045 | 5.7% / 31.8% | 2.9% / 6.5% | 1.3% / 3.0% |
| fasrc-h100-tp4 | 933 | 8.0% / 24.2% | 3.1% / 7.8% | 1.8% / 4.1% |

Both fits include the `bigdecode` profiles with decode graphs up to 1,024
requests. In real-engine replays of trace steps on four H200 GPUs
(`data/replay/h200a-tp4`), CUDA-graph decode of 400 to 1,024 requests at
contexts of 100 to 1,100 lands within -1.6% to +3.2% of measured GPU time per
range of 128 requests. The four H100 engine runs land within 3% of wall time
without calibration.

The H100 runs give a decode multiplier of 0.977, set by batches of up to 64
requests at long context, which the model overestimates by 5-9%. Decode steps
of 257 or more requests at contexts up to 1,100, the regime of Moonlight's
rollouts, take 0.7% less than the model predicts in the same runs, and would
take 1.6% more than the prediction with the multiplier. The export therefore
keeps 1.0 (`ROLLOUT_DECODE` in `perf/report.py`). H200 has
no engine runs, so its export has multipliers of 1.

Known gaps:

- An eager extend of one token over a cached prompt, as Miles admits each new
  request, is bound by the CPU time to launch it. On H200 the model predicts
  26.5 ms and the engine spends 25.6 ms launching it, but the overlap scheduler
  launches it while the previous decode step still runs. Its GPU time is 17.8 ms
  and the next step starts 20.3 ms after it starts, so the model overestimates
  the step by 30%.
- Eager decode above 512 requests is not profiled. On H200 replays the model
  underestimates it by 15%.
- The H100 prefill multiplier, 1.113, includes the first prefill of every run,
  which runs at 1.5-1.7 times the prediction.

## Engine facts the model relies on (SGLang 0.5.22)

- By default, decode CUDA graphs are captured for batch sizes up to 256, or
  512 with TP 4 on H100, and on H200 for Moonlight-16B-A3B, whose prefill
  graphs stop at 2,048 tokens. Larger decode batches run eagerly, which roughly
  doubles step time for a 1.5B model.
- With `cuda_graph_max_bs_decode=1024`, SGLang adds decode graphs every 16
  requests up to 512 and every 32 up to 1,024, and
  `cost.step_cost(..., graphs=1024)` gives the model these sizes. For Qwen3-8B
  on one and two H200 GPUs (`h200b`, `h200b-tp2`), the fit includes profiles
  taken with these graphs, decode batches of 64 to 1,024 requests
  (`data/profiles/h200b-g1024[-tp2]`, case set `bigdecode`). On held-out
  decode steps above 256 requests, the mean error is at most 1.5% and the
  median absolute error at most 2.6%. For every other setup,
  decode steps above the default limit with CUDA graphs are extrapolations.
- Prefill/extend uses "breakable" CUDA graphs up to 8192 tokens (padding at
  most 2x); MIXED batches replay the same graphs.
- H200 uses FlashAttention-3; RTX PRO 6000 (Blackwell, sm_120) uses FlashInfer.
- After each prefill chunk the radix cache de-duplicates the prompt KV, so all
  samples of a prompt share one physical copy during decode (verified by
  tracing KV slot indices).
- Measured but negligible: KV fragmentation from lockstep decoding (+1-3% on
  bandwidth-bound decode); thermal drift (none; clocks are set by the power
  cap).

## Reproducing

```sh
# one-time per node: SGLang into a node-local venv (see scripts/gpu_env.sh for
# the CUDA toolkit pins an older system CUDA needs)
UV_PROJECT_ENVIRONMENT=<node-local venv> uv sync --extra engine

# profile step times on an idle GPU (~10-30 min per model)
scripts/profile_steps.sh <host> Qwen/Qwen3-8B main probe sharing denseR
# traced runs of the real engine (GRPO-style workloads with fixed output lengths)
scripts/engine_runs.sh <host> Qwen/Qwen3-8B
# decode batches up to 1,024 with CUDA graphs: profiles of <host>-g1024[-tp<N>] are
# fitted together with those of <host>[-tp<N>], each step with its own graph sizes
SERVER_ARGS="cuda_graph_max_bs_decode=1024" scripts/profile_steps.sh <host>-g1024 Qwen/Qwen3-8B bigdecode
# fit with an ablation of the optional terms
uv run python -m rollout_sched.perf.analyze data/profiles/<host>/{,probe_,sharing_,denseR_}Qwen3-8B.jsonl --ablation
# all results + exported models
uv run python -m rollout_sched.perf.report --out data/step_model_results.md --export configs/step_model
```

## Known limitations

- Without calibration the model under-predicts real rollouts by 1-6%
  (power-capped clocks, engine-side MIXED overhead); with the optional
  multipliers held-out workloads land within about +-2% of measured wall time,
  except the case below.
- In real-engine replays of trace steps on one H200 (`data/replay/h200b`),
  the calibrated model overestimates the GPU time of CUDA-graph decode steps
  of 129 to 1,024 requests by 0.5-3.1%, depending on the batch size, and of
  fewer requests by 5.8%, where a rollout step's long tail runs. The
  decode multiplier, 1.038, comes from engine runs at the power cap, around
  1,600-1,700 MHz, while the replays ran at 1,850-1,965 MHz. The simulator's
  decode table, which gives every request the batch's mean context, also
  leaves out prefix sharing between samples. On those replays this adds
  another 2-3.5% above 128 requests.
- Qwen3-32B on one RTX PRO 6000 is KV-starved (~80k tokens): its rollouts run
  at 16-40 requests, a regime the microbenchmarks cover thinly, and decode
  there is under-predicted by 5-8%. Real deployments of a 32B model would use
  tensor parallelism.
- Small models (1.5B) are latency-bound and sensitive to kernel scheduling
  details; their microbenchmark tail (p90 ~8%) is wider than for 8B/32B.
- Dense models and DeepSeek-style MoE models with MLA are modeled, on one GPU
  or with tensor parallelism within a node (no data-parallel attention,
  pipeline or expert parallelism). TP has been checked only at TP = 2 on
  NVLink-connected H200s; larger TP sizes are fitted the same way but untested.

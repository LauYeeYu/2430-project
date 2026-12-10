"""Predict the GPU time of one engine forward step from its batch composition.

A step is a list of requests, each with ``prefix`` cached tokens and ``extend``
new tokens computed this step (decode: extend == 1). The model counts the work
the step must do and converts it to time with constants fitted per (GPU, model)
from profiles (see ``StepModel.fit``).

Core model (13 constants):

- dense GEMMs on the T new tokens, padded to the CUDA-graph bucket the engine
  replays: each is smax(FLOPs / F_gemm, bytes / B_mem), with bytes = weights +
  activation in/out and FLOPs using M rounded up to a tensor-core tile, so
  small-T steps are weight-bandwidth bound and large-T steps compute bound;
- LM head on one row per request (only the last token's logits are computed);
- attention: smax(FLOPs / F_attn, KV bytes / B_kv) over the batch, with causal
  FLOPs 4 * n_q * d * sum_i [q_i * c_i + q_i (q_i + 1) / 2] and KV bytes for
  every attended token, plus a per-request cost t_attn_req;
- element-wise ops (norms, RoPE, SiLU, KV writes) as activation bytes / B_mem;
- per-layer GPU overhead (kernel latency, which dominates small models);
- CPU launch time, which overlaps with GPU work: a step that is not one full
  CUDA graph (eager steps, and extend steps whose breakable graph launches
  attention eagerly) takes smax(GPU time, layers x launch time per layer).

Optional terms (``OPTIONS``), each with 1-2 constants:

- ``prefix_sharing``: requests that share a cached prefix (samples of one
  prompt) read the same KV pages, and re-reads mostly hit L2: KV bytes =
  unique + phi x (total - unique). Needs ``Step.group``/``Step.shared``. Up to
  30% of decode time with long shared prompts.
- ``decode_waves``: the attention kernel gives each (request, KV head, KV
  split) one CTA, which streams its KV alone on one SM, and CTAs are packed
  onto SMs in waves, so decode attention takes at least the most loaded SM's
  stream. Splits follow the backend: FlashAttention-3 (H200) splits each
  request dynamically from the padded batch (R = 33 vs 34 can differ by 20% at
  long context); FlashInfer (RTX PRO 6000) splits only when the batch does not
  fill the grid, so a long request among many short ones streams serially.
- ``mixed_straggler``: in an extend batch with a long query FA3 stops splitting,
  so a long decode row in the same (mixed) batch is one serial stream.

Tensor parallelism (``EngineConfig.tp_size`` > 1) adds 2 constants: every
rank does 1/tp of the GEMM, attention and LM-head work (``ModelSpec.shard``),
and the step pays for its collectives, one all-reduce after attention and one
after the MLP in every layer, one after the embedding and an all-gather of the
logits, as calls x t_comm + bus bytes / B_comm. The other constants are fitted
per (GPU, model, TP size).

Mixture of experts and latent attention (DeepSeek-V2/V3 style, ``ModelSpec.moe``/``mla``):

- MoE layers add 2 constants: routed experts as smax(FLOPs / F_moe, bytes / B_moe) with
  the GEMMs' p, FLOPs over the k active experts of each real (unpadded) token and bytes for
  the weights of the experts the step touches, E (1 - (1 - k/E)^T) per layer in expectation
  for T tokens routed uniformly, plus each routed row's activations. Shared experts, the
  router and the first dense layers are dense GEMMs. Experts are split by tensor parallelism
  like a dense MLP.
- MLA attention runs absorbed: per (query, key) pair 2 n_q (2 r + d_rope) FLOPs over the
  cached latent of r + d_rope values, one KV head shared by all query heads (as
  ``decode_waves`` streams it), and w_kc / w_vc as batched GEMMs on the queries. SGLang
  0.5.22 (FA3) runs eager extends with no cached prefix, or at least 8,192 cached tokens in
  all, as plain multi-head attention instead: w_kc / w_vc then expand the latent of every
  attended token into per-head keys and values (``mla_runs_mha``).

smax(a, b) = (a^p + b^p)^(1/p) is a smooth roofline: p -> inf is the hard max,
p = 1 adds the two limits; p is fitted per term.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from rollout_sched.perf.model_spec import ModelSpec

GEMM_TILE_M = 64
ATTN_BLOCK_M = 128  # FlashAttention-3 query tile (rows = query tokens x GQA group)
ATTN_BLOCK_N = 128  # FlashAttention-3 KV tile
MLA_MHA_PREFIX = 8192  # SGLANG_CHUNKED_PREFIX_CACHE_THRESHOLD


@dataclass(frozen=True)
class EngineConfig:
    """How the engine pads and dispatches a step (read from the profiler's info)."""

    decode_capture_bs: tuple[int, ...]
    prefill_capture_tokens: tuple[int, ...]
    num_sms: int = 132
    attention_backend: str = "FlashAttentionBackend"
    prefill_max_padding: float = 2.0
    tp_size: int = 1

    @classmethod
    def from_info(cls, info: dict) -> "EngineConfig":
        return cls(
            decode_capture_bs=tuple(sorted(info["decode_capture_bs"])),
            prefill_capture_tokens=tuple(sorted(info["prefill_capture_num_tokens"])),
            num_sms=info.get("num_sms", 132),
            attention_backend=info.get("attention_backend", "FlashAttentionBackend"),
            tp_size=info.get("tp_size", 1),
        )

    @property
    def flashinfer(self) -> bool:
        return self.attention_backend.startswith("FlashInfer")

    def dispatch(self, mode: str, n_reqs: int, n_tokens: int) -> tuple[bool, int]:
        """(runs as CUDA graph, padded token count) for a step."""
        buckets = self.decode_capture_bs if mode == "decode" else self.prefill_capture_tokens
        size = n_reqs if mode == "decode" else n_tokens
        if not buckets or size > buckets[-1]:
            return False, n_tokens
        padded = buckets[int(np.searchsorted(buckets, size))]
        if mode == "extend" and padded > n_tokens * self.prefill_max_padding:
            return False, n_tokens
        return True, padded


def _max_sm_load(work: np.ndarray, num_sms: int) -> float:
    """Largest per-SM sum when CTAs with the given work are packed onto SMs in waves."""
    work = np.sort(work)[::-1]
    waves = -(-len(work) // num_sms)
    loads = np.zeros(waves * num_sms)
    loads[: len(work)] = work
    loads = loads.reshape(waves, num_sms)
    loads[1::2] = loads[1::2, ::-1]  # snake order approximates longest-first packing
    return float(loads.sum(0).max())


FLASHINFER_CTAS_PER_SM = 2  # decode grid = SMs x this (checked on RTX PRO 6000)


def flashinfer_decode_sm_tokens(kv: np.ndarray, n_padded: int, n_kv_heads: int,
                                num_sms: int) -> float:
    """Largest per-SM serial KV stream (tokens, one layer) of a FlashInfer decode.

    FlashInfer's decode planner splits KV only when the batch does not fill the
    grid (batch x KV heads < grid), using the smallest uniform chunk that fits;
    otherwise every request is one CTA per head, so a long request among short
    ones streams serially.
    """
    grid = num_sms * FLASHINFER_CTAS_PER_SM
    bs = len(kv) + n_padded
    if bs * n_kv_heads >= grid:
        splits = np.ones(len(kv))
    else:
        max_chunks = grid // n_kv_heads
        lo, hi = 0, int(np.ceil(kv.max()))  # invariant: hi fits (or is the whole request)
        while hi - lo > 1:  # smallest chunk with sum ceil(kv / chunk) <= max_chunks
            mid = (lo + hi) // 2
            if np.ceil(kv / mid).sum() + n_padded <= max_chunks:
                hi = mid
            else:
                lo = mid
        splits = np.ceil(kv / hi)
    work = np.repeat(kv / splits, (splits * n_kv_heads).astype(int))
    return _max_sm_load(work, num_sms)


def fa3_decode_sm_tokens(kv: np.ndarray, n_padded: int, n_kv_heads: int, num_sms: int) -> float:
    """Largest per-SM serial KV stream (tokens, one layer) of a FlashAttention-3 decode.

    kv: attended tokens per real request; n_padded: CUDA-graph padding slots
    (seq len 1). Splits follow FA3's dynamic scheduler (per request, from the
    padded batch's total KV blocks); CTAs are packed onto SMs in waves. The
    split rule was checked against measured plateaus (e.g. 3 splits at R = 6).
    """
    nb = np.ceil(kv / ATTN_BLOCK_N)
    per_sm = np.ceil(1.1 * (nb.sum() + n_padded) * n_kv_heads / num_sms)
    splits = np.clip(np.ceil(nb / per_sm), 1, np.minimum(nb, 128))
    work = np.repeat(kv / splits, (splits * n_kv_heads).astype(int))
    return _max_sm_load(work, num_sms)


def fa3_num_splits(total_mblocks: int, num_sms: int, num_n_blocks: int,
                   max_splits: int = 128) -> int:
    """FlashAttention-3's split-KV heuristic (hopper/heuristics.h)."""
    if total_mblocks >= 0.8 * num_sms:
        return 1
    if num_n_blocks <= 4:
        return 1
    max_splits = min(max_splits, num_sms, num_n_blocks)
    eff = []
    for s in range(1, max_splits + 1):
        waves = total_mblocks * s / num_sms
        eff.append(waves / np.ceil(waves))
    best = max(eff)
    return next(s for s, e in enumerate(eff, 1) if e >= 0.85 * best)


@dataclass(frozen=True)
class Step:
    mode: str  # "decode" or "extend"
    prefix: np.ndarray  # cached tokens per request before this step
    extend: np.ndarray  # new tokens per request in this step
    # Optional prefix sharing: requests with the same group id share the first
    # shared[i] tokens of their prefix (same physical KV); a group's shared
    # tokens are stored once, at the largest extent.
    group: np.ndarray | None = None
    shared: np.ndarray | None = None

    def l2_kv_tokens(self) -> np.ndarray:
        """Per request, the KV tokens it can read from L2 because a sibling in its
        group reads the same shared prefix (averaged over the group's members)."""
        out = np.zeros(len(self.prefix))
        if self.group is None:
            return out
        g = np.asarray(self.group)
        s = np.asarray(self.shared, dtype=np.float64)
        _, inv, counts = np.unique(g, return_inverse=True, return_counts=True)
        n = counts[inv]
        return np.where(s > 0, s * (n - 1) / n, 0.0)

    def unique_kv_tokens(self) -> float:
        kv = float((np.asarray(self.prefix) + np.asarray(self.extend)).sum())
        if self.group is None:
            return kv
        total, top = {}, {}
        for g, s in zip(self.group, self.shared, strict=True):
            total[g] = total.get(g, 0) + s
            top[g] = max(top.get(g, 0), s)
        return kv - sum(total[g] - top[g] for g in total)

    @classmethod
    def decode(cls, context_lens) -> "Step":
        """Decode step where request i attends to context_lens[i] tokens (incl. its new one)."""
        ctx = np.asarray(context_lens, dtype=np.int64)
        return cls("decode", ctx - 1, np.ones_like(ctx))


# Work counted for a step. GEMM terms are per GEMM so each can be compute or
# memory bound on its own.
WORK_KEYS = (
    "gemm_flops",  # per-GEMM FLOPs with M padded to the tile, all layers (ModelSpec.gemms)
    "gemm_bytes",  # per-GEMM bytes (weights + activations), all layers
    "moe_flops",  # routed experts, all MoE layers (0 for dense models)
    "moe_bytes",
    "lm_flops",
    "lm_bytes",
    "attn_flops",
    "kv_bytes",
    "kv_unique_bytes",
    "attn_reqs",  # requests x layers
    "cp_tokens",  # extend: KV tokens on the longest single-CTA stream, x layers
    "sm_tokens",  # decode: KV tokens on the most loaded SM, x layers
    "sm_tokens_unique",
    "act_bytes",
    "comm_calls",  # tensor-parallel collectives
    "comm_bytes",  # their bus bytes (ring all-reduce: 2 (tp - 1) / tp x message)
    "layers",
    "reqs",
    "graph",
    "decode",
)


def mla_runs_mha(spec: ModelSpec, step: Step, graph: bool) -> bool:
    """Whether SGLang 0.5.22 (FA3 backend, chunked prefix cache on) runs MLA as plain
    multi-head attention: eager extends with no cached prefix or at least MLA_MHA_PREFIX
    cached tokens in all; decode and CUDA-graph extends always run absorbed."""
    if not spec.mla or step.mode != "extend" or graph:
        return False
    cached = float(np.sum(step.prefix))
    return cached == 0 or cached >= MLA_MHA_PREFIX


def step_work(spec: ModelSpec, eng: EngineConfig, step: Step) -> dict:
    """Work of one step on one GPU (one tensor-parallel rank)."""
    full, spec = spec, spec.shard(eng.tp_size)
    q = np.asarray(step.extend, dtype=np.float64)
    c = np.asarray(step.prefix, dtype=np.float64)
    n_reqs = len(q)
    n_tok = int(q.sum())
    graph, t_pad = eng.dispatch(step.mode, n_reqs, n_tok)
    b = spec.dtype_bytes
    L = spec.n_layers
    mha = mla_runs_mha(spec, step, graph)

    gemms = list(spec.gemms)
    rows = [t_pad] * len(gemms)
    if mha:  # w_kc and w_vc expand the latent of every attended token (kv_b_proj: r -> keys)
        rows[2] = rows[3] = t_pad + round(float(c.sum()))
        gemms[2] = (spec.n_q_heads * spec.qk_nope_dim, spec.kv_lora_rank, gemms[2][2])
    gemm_flops, gemm_bytes = [], []
    for m, (n, k, layers) in zip(rows, gemms, strict=True):
        m_tile = -(-m // GEMM_TILE_M) * GEMM_TILE_M
        gemm_flops.append(2.0 * m_tile * n * k * layers)
        gemm_bytes.append((n * k + m * (n + k)) * b * layers)
    gemm_flops, gemm_bytes = np.array(gemm_flops), np.array(gemm_bytes)

    moe_flops = moe_bytes = 0.0
    if spec.moe:
        k, n_exp, routed = spec.experts_per_tok, spec.n_experts, n_tok * spec.experts_per_tok
        touched = n_exp * (1.0 - (1.0 - k / n_exp) ** n_tok)  # expected distinct experts
        moe_flops = 2.0 * routed * spec.expert_params * spec.moe_layers
        moe_bytes = (touched * spec.expert_params
                     + routed * (2 * spec.hidden + 3 * spec.moe_intermediate)) * b * spec.moe_layers

    lm_rows = t_pad if step.mode == "decode" and graph else n_reqs
    lm_tile = -(-lm_rows // GEMM_TILE_M) * GEMM_TILE_M
    lm_flops = 2.0 * lm_tile * spec.vocab * spec.hidden
    lm_bytes = (spec.vocab * spec.hidden + lm_rows * spec.hidden) * b + lm_rows * spec.vocab * 4

    kv = c + q
    attended = q * c + q * (q + 1) / 2
    h, i_, hq = spec.hidden, spec.intermediate, spec.n_q_heads
    kv_heads, kv_tok_bytes = spec.n_kv_heads, spec.kv_bytes_per_token
    if not spec.mla:
        attn_flops = 4.0 * hq * spec.head_dim * attended.sum() * L
    else:
        qk, r = spec.qk_nope_dim + spec.qk_rope_dim, spec.kv_lora_rank
        if mha:  # per-head keys and values expanded from the latent
            attn_flops = 2.0 * hq * (qk + spec.v_head_dim) * attended.sum() * L
            kv_heads, kv_tok_bytes = hq, hq * (qk + spec.v_head_dim) * b * L
        else:  # absorbed: queries attend to the latent and the RoPE key (one KV head)
            attn_flops = 2.0 * hq * (2 * r + spec.qk_rope_dim) * attended.sum() * L
            kv_heads = 1
    kv_bytes = kv.sum() * kv_tok_bytes
    kv_unique_bytes = step.unique_kv_tokens() * kv_tok_bytes

    cp_tokens = sm_tokens = sm_tokens_unique = 0.0
    max_q = q.max() if n_reqs else 0
    if max_q == 1:  # decode, or decode rows run in extend mode
        n_padded = t_pad - n_reqs if step.mode == "decode" and graph else 0
        sm_load = flashinfer_decode_sm_tokens if eng.flashinfer else fa3_decode_sm_tokens
        sm_tokens = sm_load(kv, n_padded, kv_heads, eng.num_sms) * L
        l2 = step.l2_kv_tokens()
        if l2.any():
            sm_tokens_unique = sm_load(kv - l2, n_padded, kv_heads, eng.num_sms) * L
    elif step.mode == "extend":
        group = hq // kv_heads
        m_blocks = -(-int(max_q) * group // ATTN_BLOCK_M)
        n_blocks = -(-int(kv.max()) // ATTN_BLOCK_N)
        splits = fa3_num_splits(n_reqs * kv_heads * m_blocks, eng.num_sms, n_blocks)
        cp_tokens = kv.max() / splits * L

    if not (spec.mla or spec.moe):
        qd, kvd = hq * spec.head_dim, spec.n_kv_heads * spec.head_dim
        per_tok_layer = 8 * h + 2 * (qd + kvd) + 2 * kvd + 2 * qd + 3 * i_
        act_bytes = t_pad * per_tok_layer * b * L
    else:  # norms and residuals, attention, and the SiLU of the dense or shared-expert MLP
        if spec.mla:  # query RoPE, latent norm, RoPE and cache write, absorbed query, output
            rr = spec.kv_lora_rank + spec.qk_rope_dim
            attn = 2 * hq * qk + 4 * rr + 2 * hq * rr + 2 * hq * spec.v_head_dim
        else:
            qd, kvd = hq * spec.head_dim, spec.n_kv_heads * spec.head_dim
            attn = 2 * (qd + kvd) + 2 * kvd + 2 * qd
        mlp = (3 * i_ * (L - spec.moe_layers)
               + 3 * spec.n_shared_experts * spec.moe_intermediate * spec.moe_layers)
        act_bytes = t_pad * ((8 * h + attn) * L + mlp) * b

    tp = eng.tp_size
    comm_calls = comm_bytes = 0.0
    if tp > 1:
        ring = (tp - 1) / tp
        comm_calls = 2 * L + 2
        comm_bytes = ((2 * L + 1) * t_pad * h * b * 2 * ring  # all-reduces
                      + lm_rows * full.vocab * b * ring)  # logits all-gather

    return {
        "gemm_flops": gemm_flops,
        "gemm_bytes": gemm_bytes,
        "moe_flops": moe_flops,
        "moe_bytes": moe_bytes,
        "lm_flops": lm_flops,
        "lm_bytes": lm_bytes,
        "attn_flops": attn_flops,
        "kv_bytes": kv_bytes,
        "kv_unique_bytes": kv_unique_bytes,
        "attn_reqs": n_reqs * L,
        "cp_tokens": cp_tokens,
        "sm_tokens": sm_tokens,
        # the same with KV re-read from L2 not counted (equal to sm_tokens without sharing)
        "sm_tokens_unique": sm_tokens_unique if sm_tokens_unique else sm_tokens,
        "act_bytes": act_bytes,
        "comm_calls": comm_calls,
        "comm_bytes": comm_bytes,
        "layers": L,
        "reqs": n_reqs,
        "graph": float(graph),
        "decode": float(step.mode == "decode"),
    }


def stack_work(works: list[dict]) -> dict:
    return {k: np.array([w[k] for w in works]) for k in WORK_KEYS}


# Fitted constants, all positive. Throughputs in FLOP/s and B/s, times in
# seconds; p_* are smooth-max exponents minus 1.
CORE_PARAMS = (
    "F_gemm",
    "B_mem",
    "p_gemm",
    "F_attn",
    "B_kv",
    "p_attn",
    "t_attn_req",  # per request per layer
    "t_layer_decode",  # GPU overhead per layer
    "t_layer_extend",
    "t_launch_eager",  # CPU launch time per layer, eager steps
    "t_launch_graph",  # CPU launch time per layer, breakable-graph extend steps
    "p_launch",
    "t_step",
)
TP_PARAMS = ("t_comm", "B_comm")  # per collective call; bus bandwidth
MOE_PARAMS = ("F_moe", "B_moe")  # routed experts' roofline (with p_gemm)
OPTIONS = {
    "prefix_sharing": ("phi_reuse",),  # HBM share of shared-prefix re-reads, as phi/(1+phi)
    "decode_waves": ("t_sm_token", "p_sm"),  # per KV token one CTA streams (one head)
    "mixed_straggler": ("t_cp_token", "p_cp"),
}
PARAM_INIT = {
    "F_gemm": 600e12,
    "B_mem": 4.0e12,
    "p_gemm": 3.0,
    "F_attn": 400e12,
    "B_kv": 3.0e12,
    "p_attn": 1.0,
    "t_attn_req": 1e-8,
    "t_layer_decode": 10e-6,
    "t_layer_extend": 20e-6,
    "t_launch_eager": 100e-6,
    "t_launch_graph": 30e-6,
    "p_launch": 3.0,
    "t_step": 100e-6,
    "t_comm": 10e-6,
    "B_comm": 200e9,
    "F_moe": 300e12,
    "B_moe": 2.5e12,
    "phi_reuse": 1.0,
    "t_sm_token": 12e-9,
    "p_sm": 10.0,
    "t_cp_token": 5e-9,
    "p_cp": 3.0,
}


def param_names(options, tp: bool = False, moe: bool = False) -> tuple[str, ...]:
    return CORE_PARAMS + (TP_PARAMS if tp else ()) + (MOE_PARAMS if moe else ()) + tuple(
        k for o in sorted(options) for k in OPTIONS[o])


def smax(a, b, p):
    """Smooth maximum (a^p + b^p)^(1/p), computed stably."""
    m = np.maximum(a, b)
    m = np.where(m > 0, m, 1.0)
    return m * ((a / m) ** p + (b / m) ** p) ** (1.0 / p)


@dataclass
class StepModel:
    params: dict = field(default_factory=lambda: dict(PARAM_INIT))
    options: frozenset = frozenset(OPTIONS)
    tp: bool = False  # fitted on tensor-parallel steps (has TP_PARAMS)
    moe: bool = False  # fitted on a mixture-of-experts model (has MOE_PARAMS)

    def predict_work(self, w: dict) -> np.ndarray:
        """Step time in seconds."""
        if not self.tp and np.any(w["comm_calls"]):
            raise ValueError("tensor-parallel step, but the model was fitted without TP")
        if not self.moe and np.any(w["moe_flops"]):
            raise ValueError("mixture-of-experts step, but the model was fitted without MoE")
        return self.predict_parts(w)["step"]

    def predict_parts(self, w: dict) -> dict:
        """Step time and its GPU-work and CPU-launch parts, in seconds."""
        p, opt = self.params, self.options
        pg = 1.0 + p["p_gemm"]
        gemm = smax(w["gemm_flops"] / p["F_gemm"], w["gemm_bytes"] / p["B_mem"], pg).sum(-1)
        lm = smax(w["lm_flops"] / p["F_gemm"], w["lm_bytes"] / p["B_mem"], pg)

        kv, sm = w["kv_bytes"], w["sm_tokens"]
        if "prefix_sharing" in opt:
            reuse = p["phi_reuse"] / (1.0 + p["phi_reuse"])
            kv = w["kv_unique_bytes"] + reuse * (kv - w["kv_unique_bytes"])
            sm = w["sm_tokens_unique"] + reuse * (sm - w["sm_tokens_unique"])
        attn = smax(w["attn_flops"] / p["F_attn"], kv / p["B_kv"], 1.0 + p["p_attn"])
        if "mixed_straggler" in opt:
            attn = smax(attn, w["cp_tokens"] * p["t_cp_token"], 1.0 + p["p_cp"])
        if "decode_waves" in opt:
            attn = smax(attn, sm * p["t_sm_token"], 1.0 + p["p_sm"])
        attn = attn + w["attn_reqs"] * p["t_attn_req"]

        act = w["act_bytes"] / p["B_mem"]
        dec, graph = w["decode"], w["graph"]
        t_layer = dec * p["t_layer_decode"] + (1 - dec) * p["t_layer_extend"]
        gpu = gemm + lm + attn + act + w["layers"] * t_layer
        if self.moe:
            gpu = gpu + smax(w["moe_flops"] / p["F_moe"], w["moe_bytes"] / p["B_moe"], pg)
        if self.tp:
            gpu = gpu + w["comm_calls"] * p["t_comm"] + w["comm_bytes"] / p["B_comm"]
        t_launch = (1 - graph) * p["t_launch_eager"] + (1 - dec) * graph * p["t_launch_graph"]
        launch = w["layers"] * t_launch
        step = smax(gpu, launch, 1.0 + p["p_launch"]) + p["t_step"]
        return {"step": step, "gpu": gpu, "launch": launch}

    def predict(self, spec: ModelSpec, eng: EngineConfig, step: Step) -> float:
        return float(self.predict_work(stack_work([step_work(spec, eng, step)]))[0])

    def to_json(self) -> dict:
        names = param_names(self.options, self.tp, self.moe)
        return {"options": sorted(self.options), "tensor_parallel": self.tp,
                **({"moe": True} if self.moe else {}),
                "params": {k: self.params[k] for k in names}}

    @classmethod
    def from_json(cls, d: dict) -> "StepModel":
        return cls(dict(d["params"]), frozenset(d.get("options", OPTIONS)),
                   d.get("tensor_parallel", False), d.get("moe", False))

    @classmethod
    def fit(cls, work: dict, measured_s: np.ndarray, options=frozenset(OPTIONS),
            init: dict | None = None) -> "StepModel":
        """Fit the constants of the chosen terms by least squares on log(pred / measured).
        The TP (MoE) constants are fitted when the steps ran with tensor parallelism (have
        routed-expert work)."""
        options = frozenset(options)
        tp, moe = bool(np.any(work["comm_calls"])), bool(np.any(work["moe_flops"]))
        names = param_names(options, tp, moe)
        init = {**PARAM_INIT, **(init or {})}
        x0 = np.log([init[k] for k in names])
        log_y = np.log(measured_s)

        def model(x):
            return cls({**init, **dict(zip(names, np.exp(x), strict=True))}, options, tp, moe)

        sol = least_squares(lambda x: np.log(model(x).predict_work(work)) - log_y, x0,
                            method="trf", max_nfev=20000)
        return model(sol.x)


def load(path) -> tuple["StepModel", EngineConfig, dict | None]:
    """A fitted model exported by ``perf.report``: (step model, engine config,
    engine overheads incl. calibration multipliers, or None)."""
    import json
    from pathlib import Path

    d = json.loads(Path(path).read_text())
    return StepModel.from_json(d), EngineConfig.from_info(d["engine"]), d.get("overhead")

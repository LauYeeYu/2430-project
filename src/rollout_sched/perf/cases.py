"""Batch compositions to profile.

A case is ``{"mode", "prefix", "extend", "tag"}``: per-request cached-prefix
lengths and new-token counts. Decode cases have extend == 1 for every request,
and their attended context is prefix + 1. Optional ``group`` and ``shared``
lists make requests of one group share the first ``shared`` prefix tokens.

Run as ``python -m rollout_sched.perf.cases --out cases.jsonl``.
"""

import argparse
import json

import numpy as np

DECODE_BS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 40, 48, 64, 80, 96, 128, 160, 192, 224,
             256, 320, 384, 448, 512]
DECODE_CTX = [128, 512, 1024, 2048, 4096, 8192, 16384, 32768]
PREFILL_TOKENS = [16, 32, 64, 128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192,
                  12288, 16384]


def _case(mode, prefix, extend, tag, group=None, shared=None):
    case = {"mode": mode, "prefix": [int(x) for x in prefix],
            "extend": [int(x) for x in extend], "tag": tag}
    if group is not None:
        case["group"] = [int(x) for x in group]
        case["shared"] = [int(x) for x in shared]
    return case


def _lognormal_lens(rng, n, median, sigma, lo, hi):
    return np.clip(rng.lognormal(np.log(median), sigma, n), lo, hi).astype(int)


def make_cases(seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    cases = []

    # Decode, every request at the same context.
    for ctx in DECODE_CTX:
        for bs in DECODE_BS:
            cases.append(_case("decode", [ctx - 1] * bs, [1] * bs, "decode_uniform"))

    # Decode, heterogeneous contexts (tests whether sum of context is enough).
    for _ in range(120):
        bs = int(rng.integers(1, 513))
        ctx = _lognormal_lens(rng, bs, rng.uniform(200, 8000), rng.uniform(0.2, 1.5), 16, 32768)
        cases.append(_case("decode", ctx - 1, [1] * bs, "decode_random"))

    # Prefill without prefix: one request, then the same tokens split over requests.
    for t in PREFILL_TOKENS:
        cases.append(_case("extend", [0], [t], "prefill_single"))
        for r in [2, 4, 8, 16, 32]:
            if t // r >= 16:
                cases.append(_case("extend", [0] * r, [t // r] * r, "prefill_multi"))

    # Chunked prefill: one request extending over a cached prefix.
    for q in [64, 256, 1024, 2048, 4096, 8192]:
        for c in [512, 2048, 8192, 16384, 32768]:
            cases.append(_case("extend", [c], [q], "prefill_prefix"))

    # Decode requests run in extend mode (what MIXED batches do for their decode part).
    for ctx in [512, 2048, 8192]:
        for bs in [1, 8, 32, 64, 128, 256]:
            cases.append(_case("extend", [ctx - 1] * bs, [1] * bs, "extend_decodelike"))

    # Mixed: decode requests plus one or more prefill chunks.
    for _ in range(150):
        n_dec = int(rng.integers(0, 257))
        dec_ctx = _lognormal_lens(rng, n_dec, rng.uniform(300, 6000), rng.uniform(0.2, 1.2),
                                  16, 32768)
        n_pre = int(rng.integers(1, 5))
        pre_q = _lognormal_lens(rng, n_pre, rng.uniform(64, 4096), 0.8, 16, 8192)
        pre_c = np.where(rng.random(n_pre) < 0.5, 0,
                         _lognormal_lens(rng, n_pre, 2000, 1.0, 1, 32768))
        prefix = np.concatenate([pre_c, dec_ctx - 1])
        extend = np.concatenate([pre_q, np.ones(n_dec, dtype=int)])
        cases.append(_case("extend", prefix, extend, "mixed_random"))

    return cases


def make_sharing_cases(seed: int = 0) -> list[dict]:
    """Decode and mixed steps where samples of one prompt share its KV."""
    rng = np.random.default_rng(seed)
    cases = []
    for bs in [64, 128, 256]:
        for gs in [1, 4, 8, 16]:
            for p_len in [512, 2048, 8192]:
                for own in [256, 2048]:
                    ctx = np.full(bs, p_len + own)
                    group = np.arange(bs) // gs
                    shared = np.full(bs, p_len if gs > 1 else 0)
                    cases.append(_case("decode", ctx - 1, [1] * bs, "share_decode", group, shared))
    for _ in range(60):
        bs = int(rng.integers(8, 513))
        gs = int(rng.choice([2, 4, 8, 16]))
        group = np.arange(bs) // gs
        p_len = _lognormal_lens(rng, group.max() + 1, rng.uniform(200, 4000), 0.6, 16, 16384)
        own = _lognormal_lens(rng, bs, rng.uniform(100, 4000), 1.0, 1, 16384)
        ctx = p_len[group] + own
        mode = "decode" if rng.random() < 0.7 else "extend"
        prefix, extend = ctx - 1, np.ones(bs, dtype=int)
        if mode == "extend":  # add a prefill chunk, as in a mixed batch
            prefix = np.concatenate([[0], prefix])
            extend = np.concatenate([[int(rng.integers(64, 2048))], extend])
            group = np.concatenate([[-1], group])
            shared = np.concatenate([[0], p_len[group[1:]]])
        else:
            shared = p_len[group]
        cases.append(_case(mode, prefix, extend, "share_random", group, shared))
    return cases


def make_probe_cases(seed: int = 0) -> list[dict]:
    """Decode rows plus one prefill chunk, and one long decode row among short ones."""
    cases = []
    for rd in [4, 16, 64, 128]:
        for ctx in [2048, 8192, 16384]:
            for q in [0, 16, 64, 256, 1024]:
                prefix = ([0] if q else []) + [ctx - 1] * rd
                extend = ([q] if q else []) + [1] * rd
                cases.append(_case("extend", prefix, extend, "probe_mix"))
    for q in [0, 256]:
        for long_ctx in [4096, 16384, 32000]:
            prefix = ([0] if q else []) + [long_ctx - 1] + [511] * 63
            extend = ([q] if q else []) + [1] * 64
            cases.append(_case("extend", prefix, extend, "probe_straggler"))
            cases.append(_case("decode", [long_ctx - 1] + [511] * 63, [1] * 64,
                               "probe_straggler_dec"))
    return cases


def make_dense_r_cases(seed: int = 3) -> list[dict]:
    """Decode at every batch size 1..40 at long context (CUDA-graph padding, CTA waves)."""
    rng = np.random.default_rng(seed)
    cases = []
    for ctx in [4096, 12288]:
        for r in range(1, 41):
            cases.append(_case("decode", [ctx - 1] * r, [1] * r, "denseR_uniform"))
    for r in range(1, 41):
        ctx = np.clip(rng.lognormal(np.log(10000), 0.5, r), 256, 30000).astype(int)
        cases.append(_case("decode", ctx - 1, [1] * r, "denseR_hetero"))
    return cases


BIG_DECODE_BS = [64, 80, 96, 112, 128, 160, 192, 224, 256, 288, 320, 352, 384, 448, 512, 576,
                 640, 704, 768, 832, 896, 960, 992, 1024]
BIG_DECODE_CTX = [128, 256, 384, 512, 768, 1024, 2048, 4096]


def make_big_decode_cases(seed: int = 0) -> list[dict]:
    """Decode batches of 64 to 1,024 requests, for an engine with CUDA graphs up to 1,024
    (``cuda_graph_max_bs_decode=1024``): as many cases as the decode cases of ``main``, at the
    contexts of the RL trace (a 100-token prompt plus up to 4,096 generated tokens). Cases that
    do not fit the KV pool are skipped by ``bench_sglang`` (on one H200, 1,024 requests fit up
    to about 700 tokens each)."""
    rng = np.random.default_rng(seed)
    cases = []
    for ctx in BIG_DECODE_CTX:
        for bs in BIG_DECODE_BS:
            cases.append(_case("decode", [ctx - 1] * bs, [1] * bs, "bigdecode_uniform"))
    for _ in range(120):
        bs = int(rng.integers(64, 1025))
        median = rng.uniform(150, min(1500, 600_000 / bs))  # most fit one H200's pool
        ctx = _lognormal_lens(rng, bs, median, rng.uniform(0.3, 1.2), 101, 4196)
        cases.append(_case("decode", ctx - 1, [1] * bs, "bigdecode_random"))
    return cases


CASE_SETS = {"main": make_cases, "probe": make_probe_cases, "sharing": make_sharing_cases,
             "denseR": make_dense_r_cases, "bigdecode": make_big_decode_cases}


def make_replay_cases(run_dir: str, n_per_mode: int = 40, seed: int = 0) -> list[dict]:
    """Steps sampled from a traced engine run, to time the same batches in isolation."""
    from rollout_sched.perf.validate_engine import load_run, step_gpu_ms, trace_step

    rng = np.random.default_rng(seed)
    run, steps = load_run(run_dir)
    cases = []
    for mode in ("decode", "extend"):
        idx = [i for i, s in enumerate(steps) if s["mode"] == mode]
        for i in sorted(rng.choice(idx, min(n_per_mode, len(idx)), replace=False)):
            st = trace_step(steps[i], run.get("prompt_lens"))
            case = _case(mode, st.prefix, st.extend, f"replay_{mode}", st.group, st.shared)
            case.update(kv_layout="interleaved", engine_gpu_ms=step_gpu_ms(steps[i]),
                        engine_forward_mode=steps[i]["forward_mode"])
            cases.append(case)
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, help="default: the seed the set was profiled with")
    parser.add_argument("--set", choices=[*CASE_SETS, "replay"], default="main")
    parser.add_argument("--run-dir", help="engine run to sample steps from (--set replay)")
    args = parser.parse_args()
    if args.set == "replay":
        cases = make_replay_cases(args.run_dir, seed=args.seed)
    else:
        cases = CASE_SETS[args.set]() if args.seed is None else CASE_SETS[args.set](args.seed)
    with open(args.out, "w") as f:
        f.writelines(json.dumps(c) + "\n" for c in cases)


if __name__ == "__main__":
    main()

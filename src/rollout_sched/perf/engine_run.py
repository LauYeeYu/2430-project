"""Run a synthetic GRPO-style rollout through the real SGLang engine with step tracing.

Each prompt is sampled ``n_samples`` times as separate requests (as RL trainers
do); the radix cache shares the prompt prefix between them. Output lengths are
fixed per request with ``ignore_eos`` and ``max_new_tokens`` so the workload is
reproducible; for a model with a short context they are clipped to fit it (``n_clipped`` in
run.json).

Run as ``python -m rollout_sched.perf.engine_run --model-path ... --out-dir ...``.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np


def make_workload(n_prompts, n_samples, prompt_median, out_median, out_sigma, max_out, seed,
                  vocab=10000):
    """Requests as (input_ids, output lengths, rids); rid ``p<prompt>_s<sample>``."""
    rng = np.random.default_rng(seed)
    prompt_lens = np.clip(rng.lognormal(np.log(prompt_median), 0.5, n_prompts), 32, 4096)
    input_ids, out_lens, rids = [], [], []
    for p, p_len in enumerate(prompt_lens.astype(int)):
        ids = rng.integers(0, vocab, p_len).tolist()
        lens = np.clip(rng.lognormal(np.log(out_median), out_sigma, n_samples), 16, max_out)
        for s, o in enumerate(lens.astype(int)):
            input_ids.append(ids)
            out_lens.append(int(o))
            rids.append(f"p{p}_s{s}")
    return input_ids, out_lens, rids


def fit_context(input_ids, out_lens, context_len):
    """Output lengths clipped so each request fits the model's context: SGLang rejects a request
    whose prompt + max_new_tokens exceeds it and caps max_new_tokens at context - prompt - 2."""
    return [min(o, context_len - len(x) - 2) for x, o in zip(input_ids, out_lens, strict=True)]


def parse_server_arg(s: str):
    k, v = s.split("=", 1)
    for cast in (int, float):
        try:
            return k, cast(v)
        except ValueError:
            pass
    return k, {"true": True, "false": False}.get(v.lower(), v)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-prompts", type=int, default=64)
    parser.add_argument("--n-samples", type=int, default=8)
    parser.add_argument("--prompt-median", type=float, default=300)
    parser.add_argument("--out-median", type=float, default=1000)
    parser.add_argument("--out-sigma", type=float, default=0.8)
    parser.add_argument("--max-out", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--server-arg", action="append", default=[],
                        help="extra ServerArgs as key=value (repeatable)")
    args = parser.parse_args()

    from rollout_sched.perf.engine_trace import TracedEngine

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "steps.jsonl"
    trace_path.unlink(missing_ok=True)
    server_kwargs = dict(parse_server_arg(s) for s in args.server_arg)
    engine = TracedEngine(trace_path=str(trace_path), model_path=args.model_path,
                          **server_kwargs)

    # Warm up kernels outside the measured window.
    engine.generate(input_ids=[[1] * 64] * 4,
                    sampling_params={"max_new_tokens": 32, "ignore_eos": True})

    input_ids, out_lens, rids = make_workload(args.n_prompts, args.n_samples, args.prompt_median,
                                        args.out_median, args.out_sigma, args.max_out,
                                        args.seed)
    context_len = engine.tokenizer_manager.context_len
    asked, out_lens = out_lens, fit_context(input_ids, out_lens, context_len)
    sampling = [{"temperature": 1.0, "top_p": 1.0, "max_new_tokens": o, "ignore_eos": True}
                for o in out_lens]
    t0 = time.perf_counter()
    outs = engine.generate(input_ids=input_ids, sampling_params=sampling, rid=rids)
    t1 = time.perf_counter()

    # Extra steps after the window so the tracer drains the last real steps.
    for _ in range(3):
        engine.generate(input_ids=[[1] * 8], sampling_params={"max_new_tokens": 4})
    engine.shutdown()

    got = [o["meta_info"]["completion_tokens"] for o in outs]
    run = {
        "model_path": args.model_path,
        "server_args": server_kwargs,
        "workload": {k: getattr(args, k) for k in
                     ("n_prompts", "n_samples", "prompt_median", "out_median", "out_sigma",
                      "max_out", "seed")},
        "context_len": context_len,
        "n_clipped": sum(o < a for o, a in zip(out_lens, asked)),  # outputs cut to the context
        "n_requests": len(out_lens),
        "prompt_tokens": int(sum(len(x) for x in input_ids)),
        "prompt_lens": {r.split("_")[0]: len(x) for r, x in zip(rids, input_ids)},
        "output_tokens": int(sum(got)),
        "output_lens_match": got == out_lens,
        "t_start": t0,
        "t_end": t1,
        "wall_s": t1 - t0,
    }
    (out_dir / "run.json").write_text(json.dumps(run, indent=2))
    print(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()

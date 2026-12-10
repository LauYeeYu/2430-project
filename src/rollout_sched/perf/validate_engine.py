"""Compare step-model predictions with a traced run of the real engine.

Run as ``python -m rollout_sched.perf.validate_engine RUN_DIR [RUN_DIR...]
--params PARAMS.json --profile PROFILE.jsonl [--overhead OVERHEAD.json]``,
where each RUN_DIR comes from ``engine_run`` and the profile supplies the
engine's padding config (its ``info`` line).

Wall time of a run is predicted as

    head + sum over steps (wall time of the step) + tail

The overlap scheduler prepares the next step on the CPU while the GPU runs the
current one, so a step's wall time is its GPU time plus whatever scheduler work
could not be hidden:

- CUDA-graph decode: GPU time + idle_decode_graph (a few us);
- eager decode: max(GPU time + idle_decode_graph, layers x cpu_layer_eager):
  the CPU launches every kernel of the step and then schedules the next one,
  so the loop is CPU bound when the GPU work per layer is short (small
  models) and GPU bound otherwise. cpu_layer_eager is measured on a run where
  most eager steps are CPU bound and carried to other models by layer count;
- extend: GPU time + idle_extend (prefill steps do not overlap with scheduling).

head is the time to the first step and tail the time from the last step to the
results being returned. The constants are measured with ``--save-overhead`` on
one run and then used for others.

Optionally, calibration runs (``--calibrate-on``) also give multipliers on the
step model's GPU time per step kind, scale_decode, scale_prefill and
scale_mixed (measured / predicted, pooled over the runs). They absorb what
microbenchmarks do not see: under sustained rollout load the GPU sits at its
power cap and runs at a lower, mix-dependent clock (e.g. 1650 vs 1980 MHz on
H200), and the engine itself runs MIXED steps 3-10% slower than the same batch
in isolation (measured by replaying traced steps), likely because the overlap
scheduler's prefill bookkeeping runs on the GPU alongside.
"""

STEP_KINDS = {"DECODE": "decode", "EXTEND": "prefill", "MIXED": "mixed"}

import argparse
import json
from pathlib import Path

import numpy as np

from rollout_sched.perf.analyze import find_hf_config
from rollout_sched.perf.model_spec import ModelSpec
from rollout_sched.perf.step_model import EngineConfig, Step, StepModel, stack_work, step_work


def load_run(run_dir: str | Path) -> tuple[dict, list[dict]]:
    run_dir = Path(run_dir)
    run = json.loads((run_dir / "run.json").read_text())
    with open(run_dir / "steps.jsonl") as f:
        steps = [json.loads(line) for line in f]
    steps = [s for s in steps if run["t_start"] <= s["wall_launch"] <= run["t_end"]]
    steps.sort(key=lambda s: s["wall_launch"])
    return run, steps


def trace_step(s: dict, prompt_lens: dict | None) -> Step:
    """A traced step as a Step, with physical prefix sharing between samples.

    Requests are named ``p<prompt>_s<sample>`` by ``engine_run``. After each
    prefill chunk SGLang's radix cache inserts the request's KV and points the
    request at the cached copy, so samples of one prompt share their computed
    prompt prefix (min(prefix, prompt length) tokens) even when they were
    prefilled in the same batch.
    """
    rids = s.get("rids")
    prefix, extend = np.array(s["prefix"]), np.array(s["extend"])
    if not prompt_lens or not rids:
        return Step(s["mode"], prefix, extend)
    keys = [r.split("_")[0] for r in rids]
    if not all(k in prompt_lens for k in keys):
        return Step(s["mode"], prefix, extend)
    ids = {k: i for i, k in enumerate(dict.fromkeys(keys))}
    plen = np.array([prompt_lens[k] for k in keys])
    group = np.array([ids[k] for k in keys])
    return Step(s["mode"], prefix, extend, group, np.minimum(prefix, plen))


def step_gpu_ms(s: dict) -> float:
    t = s["gpu_fwd_end"] - s["gpu_start"]
    if "gpu_sample_end" in s:
        t += s["gpu_sample_end"] - s["gpu_sample_start"]
    return t


def step_kind(mode: str, graph: bool) -> str:
    return "extend" if mode == "extend" else ("decode_graph" if graph else "decode_eager")


def measure_overhead(run: dict, steps: list[dict], n_layers: int,
                     pred_ms: np.ndarray | None = None) -> dict:
    """Head, tail, GPU idle after each kind of step and eager CPU time per layer, in
    ms; with predicted step times, also the decode/extend calibration multipliers."""
    gpu = np.array([step_gpu_ms(s) for s in steps])
    start = np.array([s["gpu_start"] for s in steps])
    end = np.array([s.get("gpu_sample_end", s["gpu_fwd_end"]) for s in steps])
    idle = start[1:] - end[:-1]
    kinds = np.array([step_kind(s["mode"], s["graph"]) for s in steps])[:-1]
    out = {f"idle_{k}": float(np.median(idle[kinds == k])) if (kinds == k).any() else 0.0
           for k in ("decode_graph", "extend")}
    # Eager decode steps whose loop period exceeds their GPU time are CPU bound,
    # and their period is the CPU time of one scheduler iteration.
    eager = np.flatnonzero(kinds == "decode_eager")
    cpu_bound = eager[idle[eager] > 0.1]
    out["cpu_layer_eager"] = (
        float(np.median(gpu[cpu_bound] + idle[cpu_bound])) / n_layers
        if len(eager) and len(cpu_bound) > 0.5 * len(eager) else None
    )
    out["head"] = (steps[0]["wall_launch"] - run["t_start"]) * 1e3
    out["tail"] = (run["t_end"] - steps[-1]["wall_launch"]) * 1e3 - gpu[-1]
    if pred_ms is not None:  # sums for calibration, pooled over runs by calibration()
        kind = np.array([STEP_KINDS.get(s["forward_mode"], "prefill") for s in steps])
        warm = np.arange(len(steps)) > 0  # the first step runs cold (JIT, allocator)
        for k in STEP_KINDS.values():
            out[f"gpu_sum_{k}"] = float(gpu[kind == k].sum())
            out[f"pred_sum_{k}"] = float(pred_ms[kind == k].sum())
            out[f"gpu_sum_warm_{k}"] = float(gpu[(kind == k) & warm].sum())
            out[f"pred_sum_warm_{k}"] = float(pred_ms[(kind == k) & warm].sum())
    return out


def calibration(measured: list[dict], warm: bool = False) -> dict:
    """GPU-time multipliers per step kind, pooled over calibration runs; ``warm`` leaves out
    each run's first (cold) step.

    MIXED steps fall back to the prefill multiplier when no run had any.
    """
    out = {}
    w = "warm_" if warm else ""
    for k in STEP_KINDS.values():
        g = sum(m[f"gpu_sum_{w}{k}"] for m in measured)
        p = sum(m[f"pred_sum_{w}{k}"] for m in measured)
        out[f"scale_{k}"] = g / p if p > 0 else None
    out["scale_decode"] = out["scale_decode"] or 1.0
    out["scale_prefill"] = out["scale_prefill"] or 1.0
    out["scale_mixed"] = out["scale_mixed"] or out["scale_prefill"]
    return out


def validate(run_dir, model: StepModel, spec: ModelSpec, eng: EngineConfig,
             overhead: dict | None) -> dict:
    run, steps = load_run(run_dir)
    work = stack_work([step_work(spec, eng, trace_step(s, run.get("prompt_lens")))
                       for s in steps])
    parts = {k: v * 1e3 for k, v in model.predict_parts(work).items()}
    pred = parts["step"]
    gpu = np.array([step_gpu_ms(s) for s in steps])
    mode = np.array([s["mode"] for s in steps])
    graph_pred = work["graph"].astype(bool)
    graph_ok = np.array([s["graph"] for s in steps]) == graph_pred
    wall_ms = run["wall_s"] * 1e3
    measured = measure_overhead(run, steps, spec.n_layers, pred)
    if overhead is not None and "scale_decode" in overhead:
        kind = [STEP_KINDS.get(s["forward_mode"], "prefill") for s in steps]
        pred = pred * np.array([overhead[f"scale_{k}"] for k in kind])

    print(f"\n== {run_dir}")
    print(f"{run['model_path']}  {run['n_requests']} requests, {run['prompt_tokens']} prompt "
          f"+ {run['output_tokens']} output tokens, lengths exact: {run['output_lens_match']}, "
          f"server args: {run['server_args']}")
    print(f"steps: {len(steps)} ({(mode == 'decode').sum()} decode, "
          f"{(mode == 'extend').sum()} extend); graph dispatch predicted right: "
          f"{graph_ok.mean() * 100:.1f}%")
    for m in ("decode", "extend"):
        sel = mode == m
        if not sel.any():
            continue
        e = (pred[sel] - gpu[sel]) / gpu[sel] * 100
        print(f"  {m:6s} per-step GPU error: mean {e.mean():+.2f}%  |median| "
              f"{np.median(np.abs(e)):.2f}%  |p90| {np.percentile(np.abs(e), 90):.2f}%  "
              f"sum {(pred[sel].sum() / gpu[sel].sum() - 1) * 100:+.2f}%")
    print(f"sum GPU: measured {gpu.sum():.1f} ms, predicted {pred.sum():.1f} ms "
          f"({(pred.sum() / gpu.sum() - 1) * 100:+.2f}%)")
    print("measured overhead (ms): " + ", ".join(
        f"{k}={v:.3f}" if v is not None else f"{k}=n/a" for k, v in measured.items()
        if not k.startswith(("gpu_sum", "pred_sum"))))
    result = {"wall_ms": wall_ms, "gpu_ms": gpu.sum(), "pred_gpu_ms": pred.sum(),
              "n_steps": len(steps),
              "step_err_median": float(np.median(np.abs(pred / gpu - 1)) * 100)}
    if overhead is not None:
        step_wall = np.where(mode == "extend", pred + overhead["idle_extend"],
                             pred + overhead["idle_decode_graph"])
        eager = (mode == "decode") & ~graph_pred
        if overhead.get("cpu_layer_eager") is not None:
            step_wall[eager] = np.maximum(step_wall[eager],
                                          spec.n_layers * overhead["cpu_layer_eager"])
        step_wall[-1] = pred[-1]  # the tail covers the time after the last step
        pred_wall = overhead["head"] + step_wall.sum() + overhead["tail"]
        print(f"wall: measured {wall_ms:.1f} ms, predicted {pred_wall:.1f} ms "
              f"({(pred_wall / wall_ms - 1) * 100:+.2f}%)")
        result["pred_wall_ms"] = pred_wall
    return {**result, "measured_overhead": measured}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="*", help="engine runs to predict")
    parser.add_argument("--params", required=True, help="fitted StepModel params JSON")
    parser.add_argument("--profile", required=True, help="bench profile (for engine info)")
    parser.add_argument("--overhead", help="engine overhead JSON used to predict wall time")
    parser.add_argument("--calibrate-on", nargs="+", default=[],
                        help="runs to measure overheads (first run) and GPU-time multipliers "
                             "(pooled) on; used instead of --overhead")
    parser.add_argument("--no-scales", action="store_true",
                        help="with --calibrate-on: keep overheads but no GPU-time multipliers")
    parser.add_argument("--save-overhead", help="write the calibrated overhead JSON here")
    args = parser.parse_args()

    with open(args.profile) as f:
        info = json.loads(f.readline())["info"]
    eng = EngineConfig.from_info(info)
    model = StepModel.from_json(json.loads(Path(args.params).read_text()))

    def spec_of(run_dir):
        run = json.loads((Path(run_dir) / "run.json").read_text())
        return ModelSpec.from_hf_config(find_hf_config(run["model_path"]), run["model_path"])

    overhead = json.loads(Path(args.overhead).read_text()) if args.overhead else None
    if args.calibrate_on:
        print("## calibration runs")
        measured = [validate(r, model, spec_of(r), eng, None)["measured_overhead"]
                    for r in args.calibrate_on]
        overhead = {k: v for k, v in measured[0].items() if not k.startswith(("gpu_", "pred_"))}
        if not args.no_scales:
            overhead.update(calibration(measured))
        print("calibrated: " + ", ".join(
            f"{k}={v:.4f}" for k, v in overhead.items() if isinstance(v, float)))
        if args.save_overhead:
            Path(args.save_overhead).write_text(json.dumps(overhead, indent=2))
    if args.run_dirs:
        print("\n## predicted runs")
    for run_dir in args.run_dirs:
        validate(run_dir, model, spec_of(run_dir), eng, overhead)


if __name__ == "__main__":
    main()

"""Accuracy report of the step model over all profiled (GPU, model) pairs.

For each setup (host directory under data/profiles) and each model profiled there:

- microbenchmarks: held-out step error (fit on a random 70%, test on 30%) for
  the core model and for core + all optional terms, and for CUDA-graph decode
  steps by batch size;
- engine runs (data/engine_runs/<host>): per-step and summed GPU-time error
  and wall-time error, without calibration (overheads measured on the model's
  own grpo512 run, else on another model's) and with decode/extend calibration
  from the model's grpo512 and mixed2 runs (decode / prefill / MIXED multipliers;
  only for the other workloads, which stay held out). A model with a rollout
  regime in ``ROLLOUT_DECODE`` is calibrated without each run's cold first step and keeps its decode multiplier only if it brings the
  calibration runs' decode steps in that regime closer to measured; a model
  without calibration runs is exported with multipliers of 1.

A directory ``<host>-g<N>[-tp<M>]`` holds profiles of setup ``<host>[-tp<M>]`` run with decode
CUDA graphs up to batch N (``cuda_graph_max_bs_decode=N``), e.g. the ``bigdecode`` case set:
they are fitted together with the setup's own profiles, each step with the graphs its profile
captured, and the exported engine facts stay the setup's (SGLang's default graphs).

Run as ``python -m rollout_sched.perf.report [--out data/step_model_results.md]``; ``--only
HOST:MODEL`` (repeatable) fits and exports only those.
"""

import argparse
import contextlib
import io
import json
import re
from pathlib import Path

import numpy as np

from rollout_sched.perf.analyze import concat, find_hf_config, load_profile, merge_profiles
from rollout_sched.perf.model_spec import ModelSpec
from rollout_sched.perf.step_model import OPTIONS, StepModel, stack_work, step_work
from rollout_sched.perf.validate_engine import (
    calibration,
    load_run,
    measure_overhead,
    step_gpu_ms,
    trace_step,
    validate,
)

ROOT = Path(__file__).resolve().parents[3]
PROFILE_SETS = ("", "probe_", "sharing_", "denseR_", "frag_", "bigdecode_")
WORKLOADS = ("grpo512", "longprompt_mixed", "grpo256_longout", "mixed2")
CALIBRATION = ("grpo512", "mixed2")  # GPU-time multipliers come from these runs
DECODE_RANGES = ((1, 256), (257, 512), (513, 1024))  # batch sizes of the decode table
# Decode steps a model's RL rollouts run (largest mean context, batch range): Moonlight's
# trace has ~100-token prompts, responses up to 1,024 tokens and up to 1,024 requests per engine.
ROLLOUT_DECODE = {"Moonlight-16B-A3B": (1100, 257, 1024)}


def setups() -> dict[str, list[Path]]:
    """Profile directories per setup, the setup's own first; ``<host>-g<N>[-tp<M>]`` joins
    ``<host>[-tp<M>]``."""
    out = {}
    for d in sorted((ROOT / "data/profiles").iterdir()):
        if d.is_dir():
            out.setdefault(re.sub(r"-g\d+(?=-tp\d+$|$)", "", d.name), []).append(d)
    return {h: sorted(ds, key=lambda d: d.name != h) for h, ds in out.items()
            if ds[0].parent / h in ds}


def heldout_err(p: dict, options, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Relative error of each held-out step (fit on a random 70%), and the held-out mask."""
    work, y, _ = concat([p])
    test = np.random.default_rng(seed).random(len(y)) < 0.3
    m = StepModel.fit({k: v[~test] for k, v in work.items()}, y[~test], options)
    return m.predict_work({k: v[test] for k, v in work.items()}) / y[test] - 1, test


def heldout(p: dict, options, seed: int = 0) -> tuple[float, float]:
    err = np.abs(heldout_err(p, options, seed)[0]) * 100
    return float(np.median(err)), float(np.percentile(err, 90))


def decode_by_batch(p: dict, err: np.ndarray, test: np.ndarray) -> list[str]:
    """Mean and median |error| of held-out CUDA-graph decode steps per batch-size range."""
    w = {k: v[test] for k, v in p["work"].items()}
    graph_decode = (w["decode"] == 1) & (w["graph"] == 1)
    cells = []
    for lo, hi in DECODE_RANGES:
        sel = graph_decode & (w["reqs"] >= lo) & (w["reqs"] <= hi)
        cells.append(f"{err[sel].mean() * 100:+.1f}% / {np.median(np.abs(err[sel])) * 100:.1f}% "
                     f"({sel.sum()})" if sel.any() else "-")
    return cells


def quiet_validate(*args) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        return validate(*args)


def reference_overhead(host: str, model: str, models: list[str]) -> tuple[dict | None, str | None]:
    """Engine overheads (scheduler idle, eager CPU time, head, tail) measured on a grpo512 run
    on ``host``: the model's own, else the first other model's."""
    for m in [model] + [x for x in models if x != model]:
        ref = ROOT / f"data/engine_runs/{host}/{m}_grpo512"
        if (ref / "run.json").exists():
            run, steps = load_run(ref)
            n_layers = ModelSpec.from_hf_config(find_hf_config(run["model_path"])).n_layers
            return measure_overhead(run, steps, n_layers), m
    return None, None


def regime_ratio(run_dirs: list[Path], m: StepModel, p: dict, regime: tuple) -> float | None:
    """Measured / predicted GPU time of the runs' decode steps in a rollout regime
    (largest mean context, smallest and largest batch)."""
    max_ctx, lo, hi = regime
    measured = predicted = 0.0
    for d in run_dirs:
        run, steps = load_run(d)
        sel = [s for s in steps if s["mode"] == "decode" and lo <= len(s["extend"]) <= hi
               and np.mean(s["prefix"]) + 1 <= max_ctx]
        if sel:
            work = stack_work([step_work(p["spec"], p["eng"], trace_step(s, run.get("prompt_lens")))
                               for s in sel])
            predicted += float(m.predict_work(work).sum()) * 1e3
            measured += sum(step_gpu_ms(s) for s in sel)
    return measured / predicted if predicted else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", help="write the markdown report here")
    parser.add_argument("--export", help="write each fitted model (+ engine facts and calibrated "
                                         "overheads) to <dir>/<host>/<model>.json")
    parser.add_argument("--only", action="append", metavar="HOST:MODEL",
                        help="fit and export only this setup and model (repeatable)")
    args = parser.parse_args()
    only = {tuple(x.split(":", 1)) for x in args.only or []}

    micro_rows, decode_rows, engine_rows = [], [], []
    for host, dirs in setups().items():
        models = sorted(f.stem for f in dirs[0].glob("*.jsonl")
                        if not any(f.stem.startswith(s) for s in PROFILE_SETS if s)
                        and "_" not in f.stem.split("-")[0])
        all_models, models = models, [m for m in models if not only or (host, m) in only]
        fitted = {}
        for model in models:
            # the setup's main profile first: the exported engine facts are its
            files = [d / f"{s}{model}.jsonl" for d in dirs for s in PROFILE_SETS]
            files = [f for f in files if f.exists() and f.stat().st_size > 0]
            p = merge_profiles([load_profile(f) for f in files])
            core = heldout(p, frozenset())
            err, test = heldout_err(p, frozenset(OPTIONS))
            full = (float(np.median(np.abs(err)) * 100), float(np.percentile(np.abs(err), 90) * 100))
            micro_rows.append((host, model, p["info"]["gpu"], len(p["y"]), core, full))
            used = " + ".join(dict.fromkeys(f.parent.name for f in files))
            decode_rows.append((host, model, used, *decode_by_batch(p, err, test)))
            work, y, _ = concat([p])
            fitted[model] = (p, StepModel.fit(work, y, frozenset(OPTIONS)))

        for model in models:
            p, m = fitted[model]
            ref_overhead, ref_model = reference_overhead(host, model, all_models)
            cal_runs = [ROOT / f"data/engine_runs/{host}/{model}_{w}" for w in CALIBRATION]
            cal_runs = [d for d in cal_runs if (d / "run.json").exists()]
            cal = None
            if cal_runs:
                measured = [quiet_validate(d, m, p["spec"], p["eng"], None)["measured_overhead"]
                            for d in cal_runs]
                warm = model in ROLLOUT_DECODE  # (older exports keep the cold first step)
                cal = {**(ref_overhead or {}), **calibration(measured, warm=warm)}
                regime = ROLLOUT_DECODE.get(model)
                ratio = regime_ratio(cal_runs, m, p, regime) if regime else None
                if ratio is not None:
                    keep = abs(cal["scale_decode"] / ratio - 1) < abs(1 / ratio - 1)
                    print(f"{host} {model}: decode multiplier {cal['scale_decode']:.4f}, rollout-"
                          f"regime decode measured / predicted {ratio:.4f}: "
                          + ("kept" if keep else "dropped"))
                    cal["scale_decode"] = cal["scale_decode"] if keep else 1.0
            if args.export:
                info = p["info"]
                out = Path(args.export) / host / f"{model}.json"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps({
                    "model": p["spec"].name, "gpu": info["gpu"], "sglang": info["sglang"],
                    "engine": {"decode_capture_bs": list(p["eng"].decode_capture_bs),
                               "prefill_capture_num_tokens": list(p["eng"].prefill_capture_tokens),
                               "num_sms": p["eng"].num_sms,
                               "attention_backend": p["eng"].attention_backend,
                               "tp_size": p["eng"].tp_size},
                    **m.to_json(),
                    "overhead": cal or ref_overhead or {f"scale_{k}": 1.0
                                                        for k in ("decode", "prefill", "mixed")},
                }, indent=1))
            for w in WORKLOADS:
                run_dir = ROOT / f"data/engine_runs/{host}/{model}_{w}"
                if not (run_dir / "run.json").exists() or ref_overhead is None:
                    continue
                raw = quiet_validate(run_dir, m, p["spec"], p["eng"], ref_overhead)
                row = {"host": host, "model": model, "workload": w, "steps": raw["n_steps"],
                       "wall_s": raw["wall_ms"] / 1e3,
                       "gpu_err": raw["pred_gpu_ms"] / raw["gpu_ms"] - 1,
                       "step_med": raw["step_err_median"],
                       "wall_err": raw["pred_wall_ms"] / raw["wall_ms"] - 1,
                       "overhead_from": ref_model, "cal_wall_err": None}
                if cal is not None and w not in CALIBRATION:
                    c = quiet_validate(run_dir, m, p["spec"], p["eng"], cal)
                    row["cal_wall_err"] = c["pred_wall_ms"] / c["wall_ms"] - 1
                engine_rows.append(row)

    lines = ["## Microbenchmarks (held-out steps: fit on 70%, test on 30%)", "",
             "| host | model | GPU | steps | core: median / p90 | core + options: median / p90 |",
             "|---|---|---|---|---|---|"]
    for host, model, gpu, n, core, full in micro_rows:
        lines.append(f"| {host} | {model} | {gpu} | {n} | {core[0]:.1f}% / {core[1]:.1f}% "
                     f"| {full[0]:.1f}% / {full[1]:.1f}% |")
    ranges = " | ".join(f"B {lo}-{hi}" for lo, hi in DECODE_RANGES)
    lines += ["", "## CUDA-graph decode steps by batch size (held out, core + options)", "",
              ("Mean error / median absolute error (steps). Above SGLang's default graph limit "
               "(256; 512 with TP 4 on H100) only profiles run with more graphs "
               "(`<host>-g<N>` directories) have CUDA-graph steps."), "",
              f"| host | model | profiles | {ranges} |",
              "|---|---|---|" + "---|" * len(DECODE_RANGES)]
    for host, model, dirs, *cells in decode_rows:
        lines.append(f"| {host} | {model} | {dirs} | " + " | ".join(cells) + " |")
    lines += ["", "## Real SGLang engine runs (all held out from fitting)", "",
              ("| host | model | workload | steps | wall (s) | step error median | GPU-time sum "
               "error | wall error | wall error, calibrated |"),
              "|---|---|---|---|---|---|---|---|---|"]
    for r in engine_rows:
        cal = f"{r['cal_wall_err'] * 100:+.1f}%" if r["cal_wall_err"] is not None else "(calibration run)"
        lines.append(f"| {r['host']} | {r['model']} | {r['workload']} | {r['steps']} | "
                     f"{r['wall_s']:.1f} | {r['step_med']:.1f}% | {r['gpu_err'] * 100:+.1f}% | "
                     f"{r['wall_err'] * 100:+.1f}% | {cal} |")
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        Path(args.out).write_text(text)
        (Path(args.out).with_suffix(".json")).write_text(
            json.dumps({"micro": micro_rows, "decode": decode_rows, "engine": engine_rows},
                       indent=2))


if __name__ == "__main__":
    main()

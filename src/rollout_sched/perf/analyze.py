"""Fit the step model to profiles and report how well it predicts.

Run as ``python -m rollout_sched.perf.analyze data/profiles/h200b/*.jsonl``.
Each profile file comes from ``bench_sglang`` for one (GPU, model) pair; the
model's architecture is read from its HF config.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from rollout_sched.perf.model_spec import ModelSpec
from rollout_sched.perf.step_model import (
    OPTIONS,
    EngineConfig,
    Step,
    StepModel,
    param_names,
    stack_work,
    step_work,
)

CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs" / "models"


def find_hf_config(model_path: str) -> Path:
    for p in (Path(model_path), CONFIG_DIR / Path(model_path).name):
        if (p / "config.json").exists():
            return p / "config.json"
    raise FileNotFoundError(f"no config.json for {model_path}; add it under {CONFIG_DIR}")


def load_profile(path: str | Path, spec: ModelSpec | None = None) -> dict:
    rows, info = [], None
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            if "info" in d:
                info = d["info"]
            else:
                rows.append(d)
    spec = spec or ModelSpec.from_hf_config(find_hf_config(info["model_path"]), info["model_path"])
    eng = EngineConfig.from_info(info)
    steps, works, y, graph_measured = [], [], [], []
    for r in rows:
        prefix = np.asarray(r["prefix"], dtype=np.float64)
        if r["mode"] == "decode":
            prefix = prefix + r.get("context_offset", 0.0)
        step = Step(r["mode"], prefix, np.asarray(r["extend"], dtype=np.float64),
                    r.get("group"), r.get("shared"))
        steps.append(step)
        works.append(step_work(spec, eng, step))
        y.append((r["forward_ms"] + r["sample_ms"]) / 1e3)
        graph_measured.append(r["graph"])
    return {
        "info": info,
        "spec": spec,
        "eng": eng,
        "rows": rows,
        "steps": steps,
        "work": stack_work(works),
        "y": np.array(y),
        "tags": np.array([r["tag"] for r in rows]),
        "graph_measured": np.array(graph_measured),
    }


def load_engine_profile(run_dir: str | Path, like: dict, max_steps: int, seed: int = 0) -> dict:
    """Steps of a traced engine run (``engine_run``) in the same form as a profile.

    ``like`` is a bench profile of the same model, which supplies the engine
    config. At most ``max_steps`` randomly chosen steps are kept so a long run
    does not swamp the microbenchmarks.
    """
    from rollout_sched.perf.validate_engine import load_run, step_gpu_ms, trace_step

    run, steps = load_run(run_dir)
    rng = np.random.default_rng(seed)
    if len(steps) > max_steps:
        steps = [steps[i] for i in sorted(rng.choice(len(steps), max_steps, replace=False))]
    spec, eng = like["spec"], like["eng"]
    rows = [{**s, "tag": "engine_" + s["mode"]} for s in steps]
    step_objs = [trace_step(s, run.get("prompt_lens")) for s in steps]
    return {
        "info": like["info"],
        "spec": spec,
        "eng": eng,
        "rows": rows,
        "steps": step_objs,
        "work": stack_work([step_work(spec, eng, st) for st in step_objs]),
        "y": np.array([step_gpu_ms(s) / 1e3 for s in steps]),
        "tags": np.array([r["tag"] for r in rows]),
        "graph_measured": np.array([s["graph"] for s in steps]),
    }


def merge_profiles(ps: list[dict]) -> dict:
    out = dict(ps[0])
    for k in ("rows", "steps"):
        out[k] = [x for p in ps for x in p[k]]
    for k in ("y", "tags", "graph_measured"):
        out[k] = np.concatenate([p[k] for p in ps])
    out["work"] = {k: np.concatenate([p["work"][k] for p in ps]) for k in ps[0]["work"]}
    return out


def concat(profiles: list[dict]) -> tuple[dict, np.ndarray, np.ndarray]:
    work = {k: np.concatenate([p["work"][k] for p in profiles]) for k in profiles[0]["work"]}
    y = np.concatenate([p["y"] for p in profiles])
    tags = np.concatenate(
        [np.char.add(p["spec"].name.split("/")[-1] + ":", p["tags"]) for p in profiles]
    )
    return work, y, tags


def error_table(pred: np.ndarray, y: np.ndarray, tags: np.ndarray) -> str:
    err = (pred - y) / y
    groups = defaultdict(list)
    for t, e in zip(tags, err, strict=True):
        groups[t].append(e)
    groups["ALL"] = list(err)
    lines = [f"{'group':45s} {'n':>4s} {'mean%':>7s} {'|med|%':>7s} {'|p90|%':>7s} {'|max|%':>7s}"]
    for t in sorted(groups):
        e = np.array(groups[t])
        a = np.abs(e) * 100
        lines.append(
            f"{t:45s} {len(e):4d} {e.mean() * 100:7.2f} {np.median(a):7.2f} "
            f"{np.percentile(a, 90):7.2f} {a.max():7.2f}"
        )
    return "\n".join(lines)


def parse_options(text: str) -> frozenset:
    if text == "all":
        return frozenset(OPTIONS)
    if text in ("none", "core", ""):
        return frozenset()
    opts = frozenset(text.split(","))
    unknown = opts - set(OPTIONS)
    if unknown:
        raise SystemExit(f"unknown options {sorted(unknown)}; choose from {sorted(OPTIONS)}")
    return opts


def print_params(model: StepModel) -> None:
    for k in param_names(model.options, model.tp):
        v = model.params[k]
        if k[0] in "FB":
            print(f"  {k:16s} {v * 1e-12:10.4f} {'TFLOP/s' if k[0] == 'F' else 'TB/s'}")
        elif k.startswith("t_"):
            print(f"  {k:16s} {v * 1e6:10.4f} us")
        else:
            print(f"  {k:16s} {v:10.4f}")


def summary(pred: np.ndarray, y: np.ndarray) -> str:
    a = np.abs(pred / y - 1) * 100
    return f"|med| {np.median(a):5.2f}%  |p90| {np.percentile(a, 90):5.2f}%  |max| {a.max():6.2f}%"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("profiles", nargs="+")
    parser.add_argument("--engine-runs", nargs="*", default=[],
                        help="traced engine runs to fit on as well (matched to profiles by model)")
    parser.add_argument("--engine-max-steps", type=int, default=800)
    parser.add_argument("--options", default="all",
                        help=f"optional terms: all, none, or a comma list of {sorted(OPTIONS)}")
    parser.add_argument("--ablation", action="store_true",
                        help="report held-out error for the core model and each option")
    parser.add_argument("--save", help="write the fitted model JSON here")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    options = parse_options(args.options)

    # Files for the same model (e.g. the main sweep and extra probes) are merged.
    by_model = {}
    for path in args.profiles:
        p = load_profile(path)
        by_model.setdefault(p["spec"].name, []).append(p)
    for run_dir in args.engine_runs:
        model_path = json.loads((Path(run_dir) / "run.json").read_text())["model_path"]
        like = by_model[model_path][0]
        by_model[model_path].append(load_engine_profile(run_dir, like, args.engine_max_steps))
    profiles = [merge_profiles(ps) for ps in by_model.values()]
    for p in profiles:
        pred_graph = p["work"]["graph"].astype(bool)
        bad = np.flatnonzero(pred_graph != p["graph_measured"])
        print(f"{p['spec'].name}: {len(p['y'])} steps on {p['info']['gpu']}; "
              f"graph-dispatch mismatches: {len(bad)}")

    work, y, tags = concat(profiles)
    rng = np.random.default_rng(args.seed)
    test = rng.random(len(y)) < 0.3
    train_w = {k: v[~test] for k, v in work.items()}
    test_w = {k: v[test] for k, v in work.items()}

    if args.ablation:
        print("\nHeld-out error (fit on random 70%, test on 30%) by optional terms:")
        variants = [("core", frozenset())]
        variants += [(f"core + {o}", frozenset([o])) for o in sorted(OPTIONS)]
        variants += [("all", frozenset(OPTIONS))]
        for name, opts in variants:
            m = StepModel.fit(train_w, y[~test], opts)
            print(f"  {name:28s} ({len(param_names(opts, m.tp)):2d} constants)  "
                  f"{summary(m.predict_work(test_w), y[test])}")

    model = StepModel.fit(work, y, options)
    print(f"\nFitted constants (options: {sorted(options) or 'none'}):")
    print_params(model)
    print("\nIn-sample error (fit on everything):")
    print(error_table(model.predict_work(work), y, tags))

    held = StepModel.fit(train_w, y[~test], options)
    print("\nHeld-out error (fit on random 70%, test on 30%):")
    print(error_table(held.predict_work(test_w), y[test], tags[test]))

    if len(profiles) > 1:
        for i, p in enumerate(profiles):
            rest = [q for j, q in enumerate(profiles) if j != i]
            w_rest, y_rest, _ = concat(rest)
            m = StepModel.fit(w_rest, y_rest, options)
            _, _, t_i = concat([p])
            print(f"\nCross-model: fit without {p['spec'].name}, predict it:")
            print(error_table(m.predict_work(p["work"]), p["y"], t_i))

    if args.save:
        Path(args.save).write_text(json.dumps({
            "gpu": profiles[0]["info"]["gpu"],
            "sglang": profiles[0]["info"]["sglang"],
            "models": [p["spec"].name for p in profiles],
            **model.to_json(),
        }, indent=2))


if __name__ == "__main__":
    main()

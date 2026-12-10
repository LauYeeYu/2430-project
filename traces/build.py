"""Rebuild traces/ from the length studies and our Miles runs (see README.md for the sources).

Usage (repo root, on a node with the run copies; torch from the project venv):
    python traces/build.py --runs <dir with the two Miles run directories>
"""

import argparse
import csv
import gzip
import hashlib
import io
import shutil
from pathlib import Path

import torch

OUT = Path(__file__).resolve().parent
MOON = OUT / "moonlight-16b-a3b-gsm8k"
STEPS_PER_EPOCH = 29


def gz(src: Path, dst: Path) -> None:
    """Gzip without a name or timestamp, so rebuilding gives the same bytes."""
    with open(src, "rb") as f, open(dst, "wb") as raw, gzip.GzipFile(
            filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0) as g:
        shutil.copyfileobj(f, g)


def steps(runs: list[Path], out: Path) -> None:
    """Miles' per-step metrics (long: tag, step, value, wall_time) -> one row per training step."""
    table: dict[int, dict[str, str]] = {}
    tags: set[str] = set()
    for run in runs:
        with open(run / "metrics.csv") as f:
            for r in csv.DictReader(f):
                row = table.setdefault(int(r["step"]), {"wall_time": r["wall_time"]})
                row[r["tag"]] = r["value"]
                row["wall_time"] = max(row["wall_time"], r["wall_time"], key=float)
                tags.add(r["tag"])
    cols = ["rollout_id", "epoch", "wall_time", *sorted(tags)]
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for step in sorted(table):
            row = table[step] | {"rollout_id": step, "epoch": step // STEPS_PER_EPOCH + 1}
            w.writerow([row.get(c, "") for c in cols])


def prompts(rollout_data: Path, out: Path) -> None:
    """Question text, reference answer and prompt tokens of each prompt, from epoch 1's dumps."""
    seen: dict[str, list] = {}
    for step in range(STEPS_PER_EPOCH):
        for s in torch.load(rollout_data / f"{step}.pt", weights_only=True)["samples"]:
            pid = hashlib.sha1(s["prompt"].encode()).hexdigest()[:12]
            if pid not in seen:
                q = s["prompt"].split("<|im_user|>user<|im_middle|>", 1)[1].split("<|im_end|>", 1)[0]
                q = q.removesuffix("\n\nSolve this problem step by step. Put the final numeric answer in \\boxed{}.")
                seen[pid] = [pid, step, len(s["tokens"]) - s["response_length"], s["label"], q]
    with open(out, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0) as g, \
            io.TextIOWrapper(g, encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prompt_id", "first_rollout_id", "prompt_len", "label", "question"])
        w.writerows(sorted(seen.values(), key=lambda r: (r[1], r[0])))


def step_times(repo: Path, out: Path) -> None:
    """Moonlight's profiled forward steps on 4 H100 (TP4; graphs to 1,024 in the bigdecode set), each
    with the step model's prediction when fitted on a random 70% (``perf.report``'s held-out split)."""
    import numpy as np

    from rollout_sched.perf.analyze import load_profile, merge_profiles
    from rollout_sched.perf.report import PROFILE_SETS
    from rollout_sched.perf.step_model import OPTIONS, StepModel

    dirs = [repo / "data/profiles/fasrc-h100-tp4", repo / "data/profiles/fasrc-h100-g1024-tp4"]
    files = [f for d in dirs for s in PROFILE_SETS if (f := d / f"{s}Moonlight-16B-A3B.jsonl").exists()]
    parts = [load_profile(f) for f in files]
    p = merge_profiles(parts)
    test = np.random.default_rng(0).random(len(p["y"])) < 0.3  # the split of perf.report.heldout_err
    m = StepModel.fit({k: v[~test] for k, v in p["work"].items()}, p["y"][~test], frozenset(OPTIONS))
    pred = m.predict_work(p["work"])
    sets = [f.stem.removesuffix("Moonlight-16B-A3B").rstrip("_") or "main" for f, q in zip(files, parts)
            for _ in q["rows"]]
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "tag", "mode", "requests", "cached_tokens", "new_tokens", "graph", "measured_ms",
                    "predicted_ms", "heldout"])
        for row in zip(sets, p["rows"], p["steps"], p["y"], pred, test, strict=True):
            s, r, st, y, yp, t = row
            w.writerow([s, r["tag"], st.mode, len(st.prefix), int(st.prefix.sum()), int(st.extend.sum()),
                        int(r["graph"]), f"{y * 1e3:.4f}", f"{yp * 1e3:.4f}", int(t)])
    err = np.abs(pred[test] / p["y"][test] - 1) * 100
    print(f"step_times: {len(test)} steps, held-out median {np.median(err):.1f}%, p90 {np.percentile(err, 90):.1f}%")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, required=True, help="dir with the runs v2-reloc and v2-reloc-cont")
    ap.add_argument("--repo", type=Path, default=OUT.parent)
    a = ap.parse_args()
    MOON.mkdir(exist_ok=True)
    gz(a.repo / "data/length_study_moonlight_e5/lengths.csv", MOON / "lengths.csv.gz")
    runs = [a.runs / "v2-reloc", a.runs / "v2-reloc-cont"]
    steps(runs, MOON / "steps.csv")
    prompts(runs[0] / "rollout_data", MOON / "prompts.csv.gz")
    for run, name in zip(runs, ["recipe.json", "recipe_cont.json"]):
        shutil.copyfile(run / "recipe.json", MOON / name)
    step_times(a.repo, MOON / "h100_step_times.csv")


if __name__ == "__main__":
    main()

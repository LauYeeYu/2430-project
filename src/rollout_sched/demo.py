"""Live demo of the rollout simulation. It reproduces our reported rollout results, those of slide 11
of our final talk, from the 5-epoch Moonlight-16B-A3B trace on two simulated engines, on CPU only:
about 1.5 min with 32 workers (the default with 34 or more cores), about 5 min with 8.

Run ``scripts/demo_sim.sh [stage ...] [--quick]``, or ``python -m rollout_sched.demo``; the default
runs every stage in order:

- ``setup``: what is simulated, namely the trace, the engines, the Baseline and our design.
- ``headline``: the Baseline against our design over all 145 rollout steps, per epoch (3 s).
- ``step``: one rollout step inside the engines, as running requests over time.
- ``ladder``: the designs added one by one and each left out of ours, at six KV cache sizes
  (75 s with 32 workers; ``--quick``: 328k tokens only, 15 s).
- ``oracle``: our design told the exact lengths (each prompt's true longest response in the step for
  the ranking, the step's true mean for the reservation), which shows how much more better
  predictions could give our design (3 s).
- ``figures``: the slide-11 figures as PNG files (needs matplotlib, which the script adds).
- ``check``: the simulator against real SGLang on recorded replays of trace steps (needs
  ``data/replay``).

Every stage writes its results under ``--out`` (default ``data/demo``), and later stages read them
there. The simulator is ``sim.Rollout``, our design per engine is ``fleet.Fleet``, and
``study_replicas.simulate_step`` runs one rollout step under one config label. The output fits a
100-column terminal.
"""

import argparse
import contextlib
import gzip
import io
import json
import os
import shutil
import signal
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from rollout_sched import lengths, study_replicas
from rollout_sched.ladder_report import Ladder, report
from rollout_sched.predict import History
from rollout_sched.settings import run_time

REPO = Path(__file__).resolve().parents[2]
STUDY = REPO / "data/length_study_moonlight_e5"  # the v2-reloc run, 5 epochs
TRACE_GZ = REPO / "traces/moonlight-16b-a3b-gsm8k/lengths.csv.gz"  # tracked copy of the same CSV
HOST, MODEL, R = "fasrc-h100-tp4", "Moonlight-16B-A3B", 2
STEP_MODEL = f"configs/step_model/{HOST}/{MODEL}.json"
TALK = 328_000  # KV cache per engine in the talk: memory fraction 0.30
# KV cache per engine against SGLang's memory fraction (0.42: the real run, 656k tokens)
FRAC = {656_000: 0.42, 547_000: 0.38, 437_000: 0.34, 328_000: 0.30, 246_000: 0.27, 164_000: 0.24}
CAP = 512  # running requests per engine, Miles' limit (sglang_server_concurrency), in every row
STOCK_RATIO = 0.7  # SGLang reserves this share of a new request's max_new_tokens (sim.EngineConfig)


def ours(rank=1, gate="shadow", clip="emean", keep=1) -> str:
    """Our design's config label on each engine, the cap fixed at Miles' 512 (no Design 2).
    rank=1: Longest first; gate=shadow: Batched admission; clip=emean: Mean-length reservation;
    keep=1: Keep prompts. Every engine runs a contiguous half of each step's prompts, as in Miles."""
    return (f"fleet/split=dataset/cap={CAP}/rank={rank}/unranked=1/gate={gate}/clip={clip}"
            f"/keep={keep}")


BASE = f"default/clip=stock/graphs=all/running={CAP}"  # Miles' rollout: SGLang's own scheduling
OURS = ours()
LADDER = [("Baseline", BASE),
          ("+ Longest first", ours(1, "sglang", "stock", 0)),
          ("+ Batched admission", ours(1, "shadow", "stock", 0)),
          ("+ Mean-length reservation", ours(1, "shadow", "emean", 0)),
          ("+ Keep prompts", OURS)]
LEAVE_OUT = [("Longest first", ours(0, "shadow", "emean", 1)),
             ("Batched admission", ours(1, "sglang", "emean", 1)),
             ("Mean-length reservation", ours(1, "shadow", "stock", 1)),
             ("Keep prompts", ours(1, "shadow", "emean", 0))]
# The numbers on slide 11 of our final talk,
# rounded there to 4 places (so the demo prints 4 places too).
SLIDE = {"ours": 0.7405, "exact": 0.7147, "bound": 0.5794,
         "ladder": {"Baseline": 1.0, "+ Longest first": 0.9795, "+ Batched admission": 0.7507,
                    "+ Mean-length reservation": 0.7405, "+ Keep prompts": 0.7405},
         "loo": {"Longest first": 5.22, "Batched admission": 32.83, "Mean-length reservation": 1.37,
                 "Keep prompts": 0.0}}
STAGES = ["setup", "headline", "step", "ladder", "oracle", "figures", "check"]

TTY = sys.stdout.isatty()
PROGRESS = sys.stderr.isatty()  # a live progress line, also under `| tee log`
BOLD, DIM, OFF = ("\033[1m", "\033[2m", "\033[0m") if TTY else ("", "", "")


# ----------------------------------------------------------------------------- helpers

def head(i: int, title: str) -> None:
    print(f"\n{BOLD}━━ {i}/{len(STAGES)}  {title} {'━' * max(3, 70 - len(title))}{OFF}")


def note(text: str) -> None:
    print(f"{DIM}{text}{OFF}")


def bar(x: float, width: int = 24) -> str:
    """``x`` in [0, 1] as a bar of ``width`` cells, in eighths."""
    eighths = round(max(0.0, min(1.0, x)) * width * 8)
    return ("█" * (eighths // 8) + " ▏▎▍▌▋▊▉"[eighths % 8]).rstrip().ljust(width)


def study_dir(out: Path) -> Path:
    """The length study; unzipped from the tracked copy in ``traces/`` if ``data/`` lacks it."""
    if (STUDY / "lengths.csv").exists():
        return STUDY
    d = out / "study"
    if not (d / "lengths.csv").exists():
        d.mkdir(parents=True, exist_ok=True)
        with gzip.open(TRACE_GZ, "rb") as src, open(d / "lengths.csv", "wb") as dst:
            shutil.copyfileobj(src, dst)
    return d


def _quiet_init(init, *initargs) -> None:
    """A worker's initializer: Ctrl-C goes to the parent alone, which then stops the pool."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    init(*initargs)


def simulate(study: Path, kvs: list[int], labels: list[str], workers: int, what: str,
             init=None, job=None, steps=None) -> list[dict]:
    """``study_replicas.simulate_step`` over every step in a process pool, with a progress line."""
    st = lengths.load(study)
    steps = [int(s) for s in st.steps] if steps is None else steps
    init = init or study_replicas._init
    initargs = (str(study), HOST, 0.0, MODEL)
    init(*initargs)  # fills the step model's decode-table cache on disk once, before the workers
    jobs = [(s, R, kvs, labels) for s in steps] if job is None else steps
    job = job or study_replicas._one
    recs, t0 = [], time.time()
    ex = ProcessPoolExecutor(workers, initializer=_quiet_init, initargs=(init, *initargs))
    try:
        futs = [ex.submit(job, j) for j in jobs]
        n = len(futs)
        for i, f in enumerate(as_completed(futs), 1):
            recs += f.result()
            msg = f"  {what}: {i}/{n} rollout steps, {time.time() - t0:.0f} s"
            if PROGRESS:
                print(f"\r{msg}", end="", file=sys.stderr, flush=True)
            elif i * 4 // n > (i - 1) * 4 // n and i < n:  # every quarter, when piped
                print(msg, flush=True)
    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # uv forwards a second SIGINT
        for p in list((ex._processes or {}).values()):
            p.kill()
        ex.shutdown(wait=False, cancel_futures=True)
        print("\n  interrupted", flush=True)
        raise SystemExit(130) from None
    ex.shutdown()
    if PROGRESS:
        print("\r" + " " * 60 + "\r", end="", file=sys.stderr, flush=True)
    print(f"  {what}: {len(steps)} rollout steps x {len(kvs)} KV sizes x {len(labels)} configs "
          f"in {time.time() - t0:.0f} s ({workers} workers)")
    return recs


def save(out: Path, name: str, recs: list[dict], **meta) -> None:
    meta = {"host": HOST, "model": MODEL, "replicas": R, "steps": "all", **meta}
    (out / name).write_text(json.dumps({"meta": meta, "records": recs}))


def load(out: Path, name: str) -> list[dict] | None:
    p = out / name
    return json.loads(p.read_text())["records"] if p.exists() else None


def headline_records(args, out: Path) -> list[dict]:
    recs = load(out, "headline.json")
    if recs is None:
        note("  no headline.json in --out yet, so the headline runs first:")
        stage_headline(args, out)
        print()
        recs = load(out, "headline.json")
    return recs


def totals(recs: list[dict]) -> dict:
    """Summed makespans by (KV pool, config, epoch or "all")."""
    tot = defaultdict(float)
    for r in recs:
        for key in ("all", r["epoch"]):
            tot[(r["kv"], r["config"], key)] += r["makespan"]
    return tot


# ----------------------------------------------------------------------------- stages

def stage_setup(args, out: Path) -> None:
    study = study_dir(out)
    st = lengths.load(study)
    n_steps, n_ep = len(st.steps), int(st.epoch.max())
    per_step = len(st.length) // n_steps
    k = st.samples_per_prompt
    where = study.relative_to(REPO) if study.is_relative_to(REPO) else study
    means = ", ".join(f"{st.length[st.epoch == e].mean():.0f}" for e in range(1, n_ep + 1))
    print(f"""\
Trace      {MODEL} trained with GRPO on GSM8K: {n_ep} epochs, {n_steps} rollout steps, each
           {per_step // k} prompts x {k} samples = {per_step:,} responses of up to {st.max_len:,} tokens
           ({where}).
           Mean response per epoch: {means} tokens.
Engines    {R} data-parallel SGLang engines, TP4 on 4 H100 each. Each forward step's time comes
           from our fitted step-time model,
           {STEP_MODEL}.
KV cache   {TALK:,} tokens per engine (memory fraction {FRAC[TALK]:.2f}). The real run used 0.42
           ({max(FRAC) // 1000}k); the ladder sweeps {min(FRAC) // 1000}k to {max(FRAC) // 1000}k.
Baseline   Miles' rollout (Miles: the RL framework that produced this trace). Each engine gets a
           contiguous half of the step's prompts and runs at most {CAP} at a time; SGLang
           schedules them (its admission, its reservation, LRU eviction).
Our design The same engines, halves and cap, plus four designs (config label key):
           Longest first (rank=1), Batched admission (gate=shadow),
           Mean-length reservation (clip=emean), Keep prompts (keep=1).
           It sees only finished steps: the ranking uses earlier epochs (none in epoch 1, so
           Longest first does nothing there); the reservation is the last epoch's mean (in
           epoch 1, the mean of its finished steps).
On-policy  Both run the same {per_step:,} requests with the same sampling settings; only the order,
           start time and KV reservation of requests differ, so training is unchanged.
Code       simulator sim.py:Rollout; our design per engine fleet.py:Fleet, fleet.label_plan;
           ranking predict.py:History.suspicion; one step study_replicas.py:simulate_step.""")


def stage_headline(args, out: Path) -> None:
    recs = simulate(study_dir(out), [TALK], [BASE, OURS], args.workers, "simulating")
    save(out, "headline.json", recs, kvs=[TALK])
    tot = totals(recs)
    epochs = sorted({r["epoch"] for r in recs})
    nst = defaultdict(int)
    for r in recs:
        if r["config"] == BASE:
            nst[r["epoch"]] += 1
    print(f"\n  {'epoch':>5s} {'steps':>5s} {'Baseline':>10s} {'Our design':>11s} "
          f"{'ours/Baseline':>13s}")
    for e in [*epochs, "all"]:
        b, o = tot[(TALK, BASE, e)], tot[(TALK, OURS, e)]
        n = sum(nst.values()) if e == "all" else nst[e]
        row = f"  {e!s:>5s} {n:5d} {b:9.1f}s {o:10.1f}s {o / b:13.4f}  {bar(o / b)}"
        print(f"{BOLD}{row}{OFF}" if e == "all" else row)
    note("  rollout time: the sum over steps of each step's duration (its slower engine),\n"
         "  training excluded.")
    r = tot[(TALK, OURS, "all")] / tot[(TALK, BASE, "all")]
    print(f"\n  Our design cuts the rollout time by {1 - r:.0%}; the Baseline takes {1 / r:.2f}x as "
          f"long.  (slide 11: {SLIDE['ours']:.4f})")


def stage_step(args, out: Path) -> None:
    recs = headline_records(args, out)
    # the step of a later epoch whose ratio is closest to the overall one
    tot = totals(recs)
    overall = tot[(TALK, OURS, "all")] / tot[(TALK, BASE, "all")]
    by = {(r["step"], r["config"]): r for r in recs}
    steps = sorted({r["step"] for r in recs if r["epoch"] >= 2})
    step = min(steps, key=lambda s: abs(by[(s, OURS)]["makespan"] / by[(s, BASE)]["makespan"]
                                        - overall))
    study_replicas._init(str(study_dir(out)), HOST, 0.0, MODEL)
    traces = []
    got = study_replicas.simulate_step(study_replicas._ctx, step, R, [TALK], [BASE, OURS], traces)
    runs = []
    for (name, _), rec, (_, _, tr) in zip((("Baseline", BASE), ("Our design", OURS)), got,
                                          traces, strict=True):
        tr = np.array([(rep, t, dt, kind == "prefill", n) for rep, t, dt, kind, n in tr])
        runs.append({"name": name, "rec": rec, "trace": tr.tolist()})
    (out / "step.json").write_text(json.dumps({"step": step, "kv": TALK, "runs": runs}))
    first = [int(next(x[4] for x in r["trace"] if not x[3])) for r in runs]  # at the first decode
    max_new = study_replicas._ctx["study"].max_len
    print(f"""\
  Rollout step {step} (epoch {got[0]["epoch"]}): its ratio is the closest to the overall {overall:.4f}.
  Running requests per engine over time (▁..█ = 0..{CAP}); ^ marks prefill steps, which pause
  every running request while new ones are admitted.
  The Baseline starts at {first[0]} running, not {CAP}: SGLang reserves {STOCK_RATIO} x {max_new:,} output tokens
  per new request (the share then decays); Mean-length reservation reserves the last epoch's
  mean, {runs[1]["rec"]["clip"]} tokens. SGLang then admits a few requests each time some finish, so it
  prefills about {np.mean(runs[0]["rec"]["prefills"]):.0f} times; Batched admission waits until a whole batch fits.
""")
    T = max(max(t + dt for _, t, dt, _, _ in r["trace"]) for r in runs)
    W = max(24, min(64, shutil.get_terminal_size((100, 24)).columns - 46))
    edges = np.linspace(0, T, W + 1)
    mid = (edges[:-1] + edges[1:]) / 2
    for r in runs:
        tr = np.array(r["trace"])
        for e in range(R):
            mine = tr[tr[:, 0] == e]
            mine = mine[np.argsort(mine[:, 1])]
            start, dur, pre, n = mine[:, 1], mine[:, 2], mine[:, 3] > 0, mine[:, 4]
            end = float((start + dur).max())
            idx = np.clip(np.searchsorted(start, mid, side="right") - 1, 0, len(start) - 1)
            run = np.where((mid < end) & (mid >= start[0]), n[idx], -1)
            line = "".join(" " if x < 0 else " ▁▂▃▄▅▆▇█"[min(8, int(np.ceil(x / CAP * 8)))]
                           for x in run)
            marks = "".join("^" if h else " " for h in np.histogram(start[pre], bins=edges)[0])
            label = r["name"] if e == 0 else ""
            print(f"  {label:<11s} engine {e} |{line}| {end:4.1f} s")
            print(f"  {'':<11s}          |{marks}| {r['rec']['prefills'][e]:3d} prefills, "
                  f"{dur[pre].sum():3.1f} s")
    print(f"  {'':<11s}          0 s{'':{W - 6}s}{T:.0f} s")
    b, o = (r["rec"]["makespan"] for r in runs)
    print(f"\n  The step lasts as long as its slower engine: {b:.1f} s against {o:.1f} s "
          f"({o / b:.3f}).")


def stage_ladder(args, out: Path) -> None:
    kvs = [TALK] if args.quick else list(FRAC)
    labels = list(dict.fromkeys([c for _, c in LADDER] + [c for _, c in LEAVE_OUT]))
    recs = simulate(study_dir(out), kvs, labels, args.workers, "simulating")
    save(out, "ladder.json", recs, kvs=kvs)
    families = ([("ladder", n, [c]) for n, c in LADDER] + [("loo", "Our design", [OURS])]
                + [("loo", f"without {n}", [c]) for n, c in LEAVE_OUT])
    meta = {"host": HOST, "model": MODEL, "replicas": R, "steps": "all"}
    (out / "ladder.md").write_text(report(recs, families, meta) + "\n")
    lad = Ladder(recs)
    rel = lambda kv, c: lad.row(kv, [c], run_time(lad.m, kv, lad.picked(kv, [BASE])))
    t = lambda c, kv=TALK: run_time(lad.m, kv, [c] * len(lad.steps)).sum()
    print(f"\n  Designs added one by one, KV cache {TALK // 1000}k tokens per engine: rollout time "
          "\n  relative to the Baseline.")
    print(f"  {'':26s} {'':24s} {'all':>6s} {'ep 1':>5s} {'ep 2-5':>6s} {'prefills':>8s}"
          f" {'slide 11':>8s}")
    for name, c in LADDER:
        x = rel(TALK, c)
        print(f"  {name:26s} {bar(x['all'])} {x['all']:6.4f} {x['first']:5.3f} {x['later']:6.3f}"
              f" {x['prefills']:8.0f} {SLIDE['ladder'][name]:8.4f}")
    note("  prefills: prefill steps per engine and rollout step.")
    print("\n  Each design left out of ours: rollout time added, in % of our design's time.")
    for name, c in LEAVE_OUT:
        add = (t(c) / t(OURS) - 1) * 100
        print(f"  {name:26s} {bar(add / 40)} {add:+6.2f}%   slide 11 {SLIDE['loo'][name]:+.2f}%")
    if len(kvs) > 1:
        print("\n  Against the KV cache size: rollout time relative to the Baseline.")
        print(f"  {'KV cache per engine':26s}" + "".join(f"{kv // 1000:>8d}k" for kv in kvs))
        print(f"  {'memory fraction':26s}" + "".join(f"{FRAC[kv]:9.2f}" for kv in kvs))
        print(f"  {'Baseline (seconds)':26s}" + "".join(f"{t(BASE, kv):9.0f}" for kv in kvs))
        for name, c in LADDER[1:]:
            print(f"  {name:26s}" + "".join(f"{rel(kv, c)['all']:9.3f}" for kv in kvs))
        keep0 = LEAVE_OUT[-1][1]
        saved = {kv: 1 - t(OURS, kv) / t(keep0, kv) for kv in kvs}
        evicts = [kv for kv in kvs if any(r["prompt_recomputed"] for r in recs
                                          if r["kv"] == kv and r["config"] == keep0)]
        kv_max = max(saved, key=saved.get)
        note(f"  Keep prompts saves at most {saved[kv_max]:.1%} of the time (at {kv_max // 1000}k); "
             "it can help only when SGLang\n  evicts prompts, which here happens at "
             f"{max(evicts) // 1000 if evicts else 0}k and below.")
    print(f"\n  Full tables{' for every KV size' if len(kvs) > 1 else ''}: {out / 'ladder.md'}")


def _init_oracle(*initargs) -> None:
    study_replicas._init(*initargs)
    st = study_replicas._ctx["study"]
    study_replicas._ctx["history"] = History(st, source="current")  # sees this step's lengths


def oracle_label(st, step: int) -> str:
    """Our design told the exact lengths: prompts ranked by their longest response in this step
    (score=max on the current step), and the reservation set to this step's mean length."""
    mean = round(float(st.length[st.step_slice(step)].mean()))
    return (f"fleet/split=dataset/cap={CAP}/rank=1/unranked=1/gate=shadow/clip={mean}/keep=1"
            "/score=max")


def _oracle_step(step: int) -> list[dict]:
    ctx = study_replicas._ctx
    return study_replicas.simulate_step(ctx, step, R, [TALK], [oracle_label(ctx["study"], step)])


def stage_oracle(args, out: Path) -> None:
    base = headline_records(args, out)
    st = lengths.load(study_dir(out))
    recs = simulate(study_dir(out), [TALK], ["exact lengths"], args.workers, "simulating",
                    init=_init_oracle, job=_oracle_step, steps=[int(s) for s in st.steps])
    for r in recs:
        r["config"] = "exact"
    save(out, "oracle.json", recs, kvs=[TALK])
    tot = totals(base + recs)
    epochs = sorted({r["epoch"] for r in recs})
    print(f"\n  {'epoch':>5s} {'Baseline':>10s} {'ours/Baseline':>14s} {'exact/Baseline':>15s}")
    for e in [*epochs, "all"]:
        b = tot[(TALK, BASE, e)]
        o, x = tot[(TALK, OURS, e)] / b, tot[(TALK, "exact", e)] / b
        row = f"  {e!s:>5s} {b:9.1f}s {o:14.4f} {x:15.4f}"
        print(f"{BOLD}{row}{OFF}" if e == "all" else row)
    note("  exact: our design ranking prompts by their longest response in this very step and "
         "reserving\n  this step's true mean, instead of using earlier epochs.")
    o, x = (tot[(TALK, c, "all")] / tot[(TALK, BASE, "all")] for c in (OURS, "exact"))
    print(f"\n  With exact lengths our design would cut only {o - x:.1%} more of the Baseline's "
          f"time\n  ({x:.4f} against {o:.4f}; slide 11: {SLIDE['exact']:.4f}).")
    note(f"  The ILP lower bound on slide 11 ({SLIDE['bound']:.3f} of the Baseline, for any "
         "placement of whole\n  prompts) needs Gurobi and hours of CPU time, so it is not run live.")


def stage_figures(args, out: Path) -> None:
    try:
        import matplotlib
    except ImportError:
        print("  skipped: no matplotlib (scripts/demo_sim.sh adds it through uv)")
        return
    matplotlib.use("Agg")
    from rollout_sched import demo_figures

    made = demo_figures.make(out)
    if not made:
        print("  nothing to draw yet: run headline, step, ladder or oracle into this --out first")
        return
    print("  wrote " + ", ".join(made) + f"\n  in {out / 'figures'}")


REPLAY_DEFAULT = "default/clip=stock/graphs=stock"  # SGLang's default in perf.replay_run's labels


def _replay_name(cfg: str, cap: int | None) -> str:
    """A readable name for a ``perf.replay_run`` config label run with ``max_running_requests``."""
    if cfg.startswith(REPLAY_DEFAULT):
        return "SGLang's default" + (f", cap {cap}" if cap else "")
    if cfg.startswith("default/"):
        return "tuned default"
    c = next((p[4:] for p in cfg.split("/") if p.startswith("cap=")), "?")
    return "our design, " + ("no cap" if c == "all" else f"cap {c}")


def stage_check(args, out: Path) -> None:
    root = REPO / "data/replay/h200a-tp4/Moonlight-16B-A3B"
    study = REPO / "data/length_study_moonlight_v2default"  # the trace these replays used
    runs = sorted(root.glob("*_rep0of2/runs.jsonl"))
    if not runs or not (study / "lengths.csv").exists():
        print(f"  skipped: no replays under {root}")
        return
    from rollout_sched.perf.replay_run import compare

    recs = [json.loads(x) for p in runs for x in p.read_text().splitlines() if x]
    with contextlib.redirect_stdout(io.StringIO()):
        rows = compare(lengths.load(study), recs)
    print("  Steps of the trace replayed on a real SGLang engine (TP4 on 4 H200, one engine of "
          "two),\n  each with the same requests, order and settings as in the simulator.\n")
    by = defaultdict(dict)
    for r in rows:
        if not r["problem"]:
            key = (r["server_args"].get("max_total_tokens"), r["config"],
                   r["server_args"].get("max_running_requests"))
            by[key][r["step"]] = r
    real = lambda r: r.get("engine_s", r["wall_s"])
    print(f"  {'':63s}vs the default, same pool")
    print(f"  {'config':25s} {'KV':>5s} {'steps':>5s} {'real':>7s} {'sim':>8s} {'sim/real':>8s}"
          f"  {'real':>6s} {'sim':>6s}")
    worst = None
    for (kv, cfg, cap), rs in sorted(by.items(), key=lambda x: (-x[0][0], _replay_name(*x[0][1:]))):
        rt, sm = sum(real(r) for r in rs.values()), sum(r["sim_s"] for r in rs.values())
        name = _replay_name(cfg, cap)
        if worst is None or abs(sm / rt - 1) > abs(worst[2] - 1):
            worst = (name, kv, sm / rt, cfg)
        base = next((v for (k, c, _), v in by.items() if k == kv and c.startswith(REPLAY_DEFAULT)),
                    {})
        common = sorted(set(rs) & set(base))
        gain = ""
        if common:
            g_real = sum(real(rs[s]) for s in common) / sum(real(base[s]) for s in common)
            g_sim = sum(rs[s]["sim_s"] for s in common) / sum(base[s]["sim_s"] for s in common)
            gain = f"  {g_real:6.3f} {g_sim:6.3f}"
        print(f"  {name:25s} {kv // 1000:4d}k {len(rs):5d} {rt:6.1f}s {sm:7.1f}s {sm / rt:8.3f}{gain}")
    name, kv, ratio, cfg = worst
    why = (";\n  its decode batches above 256 run without CUDA graphs"
           if "graphs=stock" in cfg else "")
    note(f"""\
  Largest miss: {name} at {kv // 1000}k, simulated {1 - ratio:.0%} fast{why}.
  Where the simulator runs the default fast, it understates our gain over it.
  At 656k the replayed default ran with Miles' cap of 512, as the Baseline above does; at 840k
  without a cap. tuned default: SGLang's own admission with the mean-length reservation, CUDA
  graphs up to 1,024 and Keep prompts. In both pools it admits all 1,024 requests of an engine
  at once, so without a cap our design runs exactly as the tuned default.
  These replays ran on H200 with the first Moonlight run's trace (v2-default), not the H100
  setup above. Per step: python -m rollout_sched.perf.replay_run compare <study> <runs.jsonl>.""")


# ----------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="*", metavar="stage",
                    help=f"any of {', '.join(STAGES)} (default: all, in order)")
    ap.add_argument("--out", type=Path, default=REPO / "data/demo")
    ap.add_argument("--workers", type=int, default=max(1, min(32, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--quick", action="store_true", help="the ladder at 328k tokens only")
    args = ap.parse_args()
    bad = sorted(set(args.stages) - set(STAGES))
    if bad:
        ap.error(f"unknown stages {bad}; pick from {', '.join(STAGES)}")
    args.out.mkdir(parents=True, exist_ok=True)
    todo = [s for s in STAGES if s in (args.stages or STAGES)]
    funcs = {"setup": ("What is simulated", stage_setup),
             "headline": ("Baseline vs our design, all rollout steps", stage_headline),
             "step": ("Inside one rollout step", stage_step),
             "ladder": ("Each design's share of the gain", stage_ladder),
             "oracle": ("Our design given the exact lengths", stage_oracle),
             "figures": ("Slide 11 figures", stage_figures),
             "check": ("Simulator vs the real engine", stage_check)}
    t0 = time.time()
    for s in todo:
        title, f = funcs[s]
        head(STAGES.index(s) + 1, title)
        f(args, args.out)
    print(f"\n{DIM}done in {time.time() - t0:.0f} s; results in {args.out}{OFF}")


if __name__ == "__main__":
    main()

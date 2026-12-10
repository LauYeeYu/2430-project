"""Simulate every rollout step of a length study on R data-parallel engines under a grid of
policies (as ``study_settings`` does for one engine).

Config labels:

- ``default/clip=<c>/graphs=<g>/keep=<0|1>[/running=<n>]``: SGLang's default on every replica,
  prompts split in contiguous blocks in dataset order (``sched.StaticSplit``), as RL frameworks
  do, with at most ``running`` requests running on each (SGLang's ``--max-running-requests``;
  Miles caps them at 512); ``clip=emean/graphs=all/keep=1`` is the tuned default (Designs 4-6);
- ``fleet/split=<dataset|deal|heddle>/light=<k>[/lights=<L>]/cap=<n|all>/queue=<0|1>``: our
  design on every
  replica (``fleet.Fleet``), with ``clip`` (Design 4, default ``emean``), ``graphs`` (Design 5,
  default ``all``), ``score`` (Design 1, default ``max_all``), ``keep`` (Design 6, default 1)
  and ``evict`` as in ``study_settings``. ``deal`` with ``light=k`` and no queue is our design
  across replicas. ``heddle`` places groups as Heddle does (``fleet.heddle_split``), on each
  prompt's lengths in its latest earlier epoch, rescaled for drift (the mean of recent steps
  without history). ``rank=0`` keeps dataset order (Design 1 off), ``floor=<n|auto>`` sets
  Design 3's batch and ``gate=sglang`` drops it (SGLang admits whatever fits, with its
  ``batch_is_full`` latch); ``unranked=1`` applies the cap also without a ranking (epoch 1).
  ``fleet/split=dataset/cap=512/rank=0/unranked=1/gate=sglang/clip=stock/keep=0`` is
  ``default/clip=stock/graphs=all/running=512`` (``fleet.label_plan``).

Each replica first prefills the prompts bound to it (``seed``); prompts bound later are
computed when their replica admits them. The cap applies only once a ranking exists (unless
``unranked=1``), and the light replica too. Prompts have the study's own lengths if it has them
(``lengths.LengthStudy.prompt_len``), else ``PROMPT_LEN`` tokens. Records hold the fleet's
makespan, the cap applied (None: none) and, per replica, its prefill steps and peak batch.

``--noise`` multiplies every prompt's history by one log-normal factor per prompt and epoch, as in
``study_settings``' sensitivity sweeps (``predict.History``); it reaches the ranking and Heddle's
predictions. (There is no ``--source current``: ``score=max_all`` ranks by earlier epochs only, so
only Heddle's predictions would see the current epoch.)

``light_hit``: whether the light replica holds every group that reaches the step's longest
length (ties at the 4,096-token limit are common), the hit rate of ``docs/design.md``.

Run as e.g. ``python -m rollout_sched.study_replicas <study> --replicas 2 --host h200b-tp2
[--model Qwen3-8B] --kvs 1709227 --configs grid --out data/replicas/h200tp2_r2.json [--steps
0-28]``.
"""

import argparse
import dataclasses
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from rollout_sched import lengths
from rollout_sched.bound import fit_envelope
from rollout_sched.cost import step_cost
from rollout_sched.fleet import Fleet, heddle_split, label_plan
from rollout_sched.predict import History
from rollout_sched.sched import StaticSplit
from rollout_sched.sim import EngineConfig, Rollout
from rollout_sched.study import PROMPT_LEN
from rollout_sched.study_settings import CAPS, clip_for, epoch_means

_ctx = {}


def parse(label: str) -> dict:
    kind, *parts = label.split("/")
    out = {"kind": kind, "clip": "emean", "graphs": "all", "evict": "1", "keep": "1"}
    if kind == "default":
        out.update(clip="stock", graphs="stock", keep="0", running="all")
    elif kind == "fleet":
        out.update(split="deal", light="0", lights="1", cap="all", queue="0", score="max_all",
                   rank="1", floor="auto", unranked="0", gate="shadow")
    else:
        raise ValueError(f"{label}: unknown kind {kind!r}")
    keys = dict(p.split("=", 1) for p in parts)
    if set(keys) - set(out):
        raise ValueError(f"{label}: unknown keys {sorted(set(keys) - set(out))}")
    out.update(keys)
    if out.get("gate", "shadow") not in ("shadow", "sglang"):
        raise ValueError(f"{label}: gate=shadow or gate=sglang")
    return out


def grid(R: int, groups: int = 128) -> list[str]:
    """The policies compared at R replicas: SGLang's default, the tuned default (and without
    Design 6); our design on a dataset-order split and on Heddle's placement, with the cap
    replayed; our design on a dealt split, with the light replica's group count and the cap
    replayed, without and with the queue, and with L = 2, 4, ... light replicas up to half the
    fleet. Caps are Design 2's candidates, as on one engine (a replica may hold more than an
    even share, e.g. the others beside a light replica); light counts per light replica are 0
    (none) and the halvings of half an even share of the step's ``groups``."""
    caps = list(CAPS)
    lights = [0]
    k = groups // R // 2
    while R > 1 and k >= 1:
        lights.append(k)
        k //= 2
    out = ["default/clip=stock/graphs=stock", "default/clip=emean/graphs=all/keep=1",
           "default/clip=emean/graphs=all"]
    out += [f"fleet/split=dataset/cap={c}" for c in caps]
    if R > 1:
        out += [f"fleet/split=heddle/cap={c}" for c in caps]
    out += [f"fleet/split=deal/light={k}/cap={c}/queue={q}" for q in (0, 1) for k in lights
            for c in caps]
    L = 2
    while L <= R // 2:
        out += [f"fleet/split=deal/light={k}/lights={L}/cap={c}/queue=0" for k in lights[1:]
                for c in caps]
        L *= 2
    return out


def seed_static(sim: Rollout) -> None:
    """``StaticSplit``'s blocks, each prefilled on its replica before the step."""
    groups = np.unique(sim.group)
    for i, chunk in enumerate(np.array_split(groups, len(sim.replicas))):
        sim.warm_up(np.flatnonzero(np.isin(sim.group, chunk)), replica=i, timed=True)


def context(st, stock, graphs, noise: float = 0.0) -> dict:
    """What every step's simulation reads: the study, its epoch means, the history, and the step
    costs with the setup's default CUDA graphs (``stock``) and with graphs up to 1,024."""
    return {"study": st, "means": epoch_means(st), "history": History(st, noise=noise),
            "stock": stock, "graphs": graphs}


def _init(study_dir, host, noise=0.0, model="Qwen3-8B"):
    st = lengths.load(study_dir)
    batch = max(1024, int(np.bincount(st.step).max()))  # a replica may run a whole step
    _ctx.update(context(st, step_cost(host, model, max_batch=batch),
                        step_cost(host, model, 1024, max_batch=batch), noise))


def simulate_step(ctx: dict, step: int, R: int, kvs, labels,
                  traces: list | None = None) -> list[dict]:
    """One record per (KV pool, label) of ``step`` on ``R`` replicas. With ``traces``, also appends
    (KV pool, label, actions) per run, the actions (a prefill step or a run of decode steps) as
    ``Rollout.trace`` records them, from the end of the prompts' warm-up."""
    st, H = ctx["study"], ctx["history"]
    s = st.step_slice(step)
    prompts, L = st.prompt[s], st.length[s]
    grp = np.unique(prompts, return_inverse=True)[1]
    P = st.prompt_lens(s, PROMPT_LEN)
    epoch = int(st.epoch[s][0])
    longest = {int(g) for g in grp[L == L.max()]}  # every group at the step's longest length
    out = []
    for kv in kvs:
        for label in labels:
            c = parse(label)
            clip = clip_for(c["clip"], st, step, epoch, ctx["means"])
            eng = EngineConfig(kv_tokens=kv, clip_new_tokens=clip, max_new_tokens=st.max_len,
                               evict=c["evict"] == "1", keep_prompts=c["keep"] in ("1", "2"),
                               release_prompts=c["keep"] == "2")
            cost = ctx["stock"] if c["graphs"] == "stock" else ctx["graphs"]
            rec = {"step": int(step), "epoch": epoch, "kv": kv, "replicas": R, "config": label,
                   "clip": clip}
            if c["kind"] == "default":
                cap = None if c["running"] == "all" else int(c["running"])
                if cap is not None:
                    eng = dataclasses.replace(eng, max_running=cap)
                sched = StaticSplit()
                sim = Rollout(cost, R, grp, P, L, engine=eng)
                seed_static(sim)
            else:
                order, cap, light, floor = label_plan(c, H, prompts, step, eng, float(P.mean()))
                if cap is not None and cap < len(L):  # the cap is SGLang's --max-running-requests
                    eng = dataclasses.replace(eng, max_running=cap)
                assign = None
                if c["split"] == "heddle":
                    if "env" not in ctx:
                        ctx["env"] = fit_envelope(ctx["graphs"])
                    hist, pool = H.prior(prompts, step)
                    guess = float(pool.mean()) if len(pool) else float(clip)
                    lens = {int(g): (hist[i] if len(hist[i]) else np.full(8, guess))
                            for g, i in zip(*np.unique(grp, return_index=True), strict=True)}
                    assign = heddle_split(lens, ctx["env"], R, float(P.mean()))
                sched = Fleet(grp, order, R, cap, floor, "given" if assign else c["split"], light,
                              c["queue"] == "1", assign=assign, lights=int(c["lights"]),
                              groups=c["gate"] != "sglang")
                sim = Rollout(cost, R, grp, P, L, engine=eng)
                sched.seed(sim)
                held = {int(grp[r]) for i in range(sched.lights) for r in sched.initial[i]}
                rec["light_hit"] = bool(light and longest <= held)
            if traces is not None:
                sim.trace = []
            res = sim.run(sched)
            if traces is not None:
                traces.append((kv, label, sim.trace))
            rec.update(makespan=res["makespan"], retractions=int(sum(res["retractions"])),
                       prompt_recomputed=res["prompt_recomputed"],
                       late=getattr(sched, "late", 0), cap=cap, prefills=res["prefill_steps"],
                       peak=res["peak_batch"])
            out.append(rec)
    return out


def _one(args):
    return simulate_step(_ctx, *args)


def select_steps(st, spec: str) -> list[int]:
    """``all``, or e.g. ``26-28,55`` (steps not in the study are an error)."""
    if spec == "all":
        return [int(s) for s in st.steps]
    out = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out += range(int(lo), int(hi or lo) + 1)
    missing = sorted(set(out) - set(st.steps.tolist()))
    if missing:
        raise ValueError(f"steps {missing} are not in the study")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study")
    ap.add_argument("--out", required=True)
    ap.add_argument("--replicas", type=int, required=True)
    ap.add_argument("--host", default="h200b-tp2", help="step model of each replica")
    ap.add_argument("--model", default="Qwen3-8B", help="configs/step_model/<host>/<model>.json")
    ap.add_argument("--kvs", default="1709227", help="KV pool of each replica")
    ap.add_argument("--steps", default="all", help="'all' or e.g. 26-28,55-57")
    ap.add_argument("--configs", required=True,
                    help="comma-separated labels, @file with one label per line, or grid")
    ap.add_argument("--noise", type=float, default=0.0, help="log-normal error on history")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    st = lengths.load(args.study)
    steps = select_steps(st, args.steps)
    if args.configs == "grid":
        labels = grid(args.replicas, len(np.unique(st.prompt[st.step_slice(steps[0])])))
    elif args.configs.startswith("@"):
        labels = Path(args.configs[1:]).read_text().split()
    else:
        labels = args.configs.split(",")
    for lab in labels:
        parse(lab)
    kvs = [int(k) for k in args.kvs.split(",")]
    t0 = time.time()
    init = (args.study, args.host, args.noise, args.model)
    _init(*init)  # fill the decode-table caches once
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=init) as ex:
        recs = [r for rs in ex.map(_one, [(s, args.replicas, kvs, labels) for s in steps],
                                   chunksize=1) for r in rs]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"meta": {"host": args.host, "model": args.model,
                                                   "kvs": kvs, "replicas": args.replicas,
                                                   "noise": args.noise, "steps": args.steps},
                                          "records": recs}))
    print(f"{len(recs)} records in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

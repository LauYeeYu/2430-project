"""One engine, every step of a length study, over a grid of design settings.

Run as ``python -m rollout_sched.study_settings <length_study dir> --out <json> [--host h200b-tp2]
[--model Qwen3-8B] [--kvs ...] [--configs ...] [--source last|current] [--noise 0.5]``. Each
record holds the makespan and counters of one (step, KV size, config). Prompts have the study's
own lengths if it has them (``lengths.LengthStudy.prompt_len``), else ``PROMPT_LEN`` tokens. A
config is a ``/``-separated label:

- ``default/clip=<c>/graphs=<g>[/running=<n>]``: SGLang's default, all requests sent at once,
  at most ``running`` of them running (``--max-running-requests``; Miles caps them at 512);
- ``ours/cap=<n|all>/floor=<n|auto>/clip=<c>/check=<0|1>/retract=<length|priority>``: our
  design (``shadow.make_shadow``) with at most ``cap`` running requests, admission batches of at
  least ``floor`` (``auto``: Design 3's min(64, 1/8 of an empty engine's admission)), and the
  cap applied only while the ranking holds if ``check=1`` (Design 2's check). Retracted first:
  SGLang's default (fewest generated tokens) or, with ``priority``, the lowest-ranked request.
  CUDA graphs cover every batch up to the step's request count, so that every cap runs with
  graphs. ``rank=0`` keeps dataset order instead of longest first (no length information),
  and ``score=<max|emax|emax_all|max_all>[+fail|+failall]`` picks the ranking score
  (``History.suspicion``). ``unranked=1`` applies the cap also without a ranking (epoch 1), and
  ``gate=sglang`` drops Design 3: SGLang admits whatever fits, with its ``batch_is_full`` latch
  (``Shadow(groups=False)``). ``ours/cap=512/rank=0/unranked=1/gate=sglang/clip=stock/keep=0``
  is ``default/clip=stock/graphs=all/running=512``;
- ``exact/cap=<n|all>/floor=...``: the same with every true length known, longest first.

``clip`` is the memory SGLang reserves for each new request's output
(``SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION``): ``stock`` (4,096), ``mean`` (the mean response
length of the previous epoch; ``stock`` in epoch 1), ``emean`` (the same, but in epoch 1 the
mean of the steps finished so far; ``stock`` before the first), ``emed`` (as ``emean``, with the
median length instead of the mean), ``rmean`` (the mean of the last epoch's worth of finished
steps; ``stock`` before the first), a number of tokens, or a clip per request (a patched
SGLang): ``pmean`` / ``pmax`` (the mean / longest of the prompt's samples in its latest earlier
epoch, rescaled for drift; ``mean`` without history) or ``true`` (the request's true length, a
reference). ``graphs`` is ``stock`` (the setup's default CUDA-graph
limit) or ``all``. ``mixed=1`` turns on mixed prefill and decode steps
(``--enable-mixed-chunk``) for either kind. ``keep=1`` is Design 6: SGLang's priority eviction
with the step's prompts above every response (``sim.EngineConfig.keep_prompts``); ``keep=2``
also drops a prompt to a response's priority once its samples are all done
(``release_prompts``). ``swap=<GB/s>`` swaps retracted requests' KV out to host memory instead
of recomputing it, over a host link of that bandwidth per GPU (``inf``: free copies; at or below
``sim.swap_breakeven_gbps`` it never swaps), within ``host=<GiB|all>`` of host memory per GPU
(``all``: no limit) and recomputing the rest (``sim.EngineConfig.swap_gbps``); ``resume=first``
re-admits them before any other waiting request (``swap_first``), not behind every request
already sent (``resume=queue``, SGLang's order). Its records add the swap counters
(``SWAP_KEYS``).

Every step starts by prefilling its prompts once (``seed_prompts``, timed), as SGLang's parallel
sampling does, and SGLang's radix cache may evict them before their samples start
(``sim.EngineConfig.evict``). ``evict=0`` keeps the earlier model instead: each prompt is computed
with its group's first prefill and stays cached for the whole step.

``rollout_sched.settings`` then picks each epoch's config by replaying the previous epoch.
"""

import argparse
import dataclasses
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from rollout_sched import lengths, shadow
from rollout_sched.cost import step_cost
from rollout_sched.predict import History
from rollout_sched.sched import StaticSplit
from rollout_sched.sim import SWAP_KEYS, EngineConfig, Rollout
from rollout_sched.study import PROMPT_LEN

KVS = (1_709_227, 288_680, 150_000)
STOCK_CLIP = 4096
_ctx = {}


def parse(label: str) -> dict:
    kind, *parts = label.split("/")
    if kind not in ("default", "ours", "exact"):
        raise ValueError(f"{label}: unknown kind {kind!r}")
    out = {"kind": kind, "cap": "all", "floor": "auto", "clip": "stock", "graphs": "all",
           "check": "0", "retract": "length", "rank": "1", "mixed": "0", "score": "max",
           "evict": "1", "share": "0", "keep": "0", "swap": "off", "host": "all",
           "resume": "queue", "running": "all", "unranked": "0", "gate": "shadow"}
    if kind == "default":
        out["graphs"] = "stock"
    keys = dict(p.split("=", 1) for p in parts)
    if set(keys) - set(out):
        raise ValueError(f"{label}: unknown keys {sorted(set(keys) - set(out))}")
    out.update(keys)
    if out["gate"] not in ("shadow", "sglang"):
        raise ValueError(f"{label}: gate=shadow or gate=sglang")
    return out


def grid(caps, floors, clips, checks=("0",), retracts=("length",), kind="ours") -> list[str]:
    return [f"{kind}/cap={c}/floor={f}/clip={k}/check={h}/retract={r}"
            for c in caps for f in floors for k in clips for h in checks for r in retracts]


CAPS = ("all", *range(128, 769, 64))  # Design 2's candidates: no cap, multiples of 64


def grids() -> dict[str, list[str]]:
    """Named config sets (``--configs grid:<name>``)."""
    clips = (64, 128, 192, 256, 384, 512, 1024, 2048, "rmean", "pmean", "pmax", "true")
    main = ["default/clip=stock/graphs=stock", "default/clip=stock/graphs=stock/mixed=1",
            "default/clip=emean/graphs=all", "default/clip=emean/graphs=all/mixed=1",
            "ours/cap=256/floor=auto/clip=stock/check=1/graphs=stock",  # the midterm design
            "ours/cap=512/floor=auto/clip=stock/check=1/graphs=stock"]  # on four H100 GPUs
    main += grid(CAPS, ("auto",), ("emean",))
    main += [x + "/mixed=1" for x in grid(CAPS, ("auto",), ("emean",))]
    main += grid(CAPS, ("auto",), ("emean",), kind="exact")
    # the current design: ranking over every earlier epoch, reservation from the last epoch's
    # worth of finished steps (rmean) or from the previous epoch (emean)
    main += ["default/clip=rmean/graphs=all", "default/clip=rmean/graphs=all/mixed=1"]
    for clip in ("emean", "rmean"):
        main += [x + "/score=max_all" for x in grid(CAPS, ("auto",), (clip,))]
    main += [x + "/score=max_all/mixed=1" for c in ("emean", "rmean")
             for x in grid(CAPS, ("auto",), (c,))]
    main += grid(CAPS, ("auto",), ("rmean",), kind="exact")
    main += grid((256, 384), ("auto",), ("stock",))
    main += [x + "/graphs=stock" for x in grid((128, 192, 256, "all"), ("auto",), ("emean",))]
    explore = [f"default/clip={c}/graphs={g}" for c in ("stock", "mean", "rmean")
               for g in ("stock", "all")]
    explore += grid(CAPS[1:], (16, 32, 64, 128, "auto"), ("stock", "mean"), ("0", "1"))
    explore += grid(("all",), (16, 32, 64, 128, "auto"), ("stock", "mean"))
    explore += grid((256, 384, "all"), ("auto",), ("mean",), ("0",), ("priority",))
    explore += grid((256, 384, 512, "all"), ("auto",), ("mean",), kind="exact")
    # Design 6 on every config but SGLang's default and the midterm design (stock settings)
    stock = ("default/clip=stock/", "ours/cap=256/floor=auto/clip=stock/check=1/graphs=stock",
             "ours/cap=512/floor=auto/clip=stock/check=1/graphs=stock")
    main += [x + "/keep=1" for x in main if not x.startswith(stock)]
    reservation = grid(("all", 256, 384), ("auto",), clips, ("0",), ("length", "priority"))
    reservation += [f"default/clip={c}/graphs=all" for c in clips]
    sens = ["default/clip=stock/graphs=stock", "default/clip=mean/graphs=all"]
    sens += grid(CAPS, ("auto",), ("mean",)) + grid(CAPS[1:], ("auto",), ("mean",), ("1",))
    sens += [f"ours/cap={c}/floor=auto/clip=mean/rank=0" for c in CAPS]
    sens += grid(CAPS, ("auto",), ("mean",), kind="exact")
    sens += grid(("all", 256, 384, 512), ("auto",), ("true",), kind="exact")
    sens += grid(("all", 256, 384), ("auto",), ("pmax", "true"))
    sens += [x + "/keep=1" for x in sens if not x.startswith("default/clip=stock/")]
    return {"main": main, "explore": explore, "reservation": reservation, "sensitivity": sens}


def seed_prompts(sim: Rollout, sched, timed: bool = False) -> None:
    """Start ``sim`` with every prompt in the radix cache, prefilled in the order the requests
    are sent (``Shadow``'s admission order, else by index), as SGLang's parallel sampling and
    ``replay_run`` do before a step; ``timed``: the prefill counts in the step's time. ``Shadow``
    mirrors the cache in a set of its own, which ``start`` resets."""
    order = sched.order if isinstance(sched, shadow.Shadow) else None
    for i in range(len(sim.replicas)):
        sim.warm_up(order, replica=i, timed=timed)
    if isinstance(sched, shadow.Shadow):
        groups = {int(g) for g in np.unique(sim.group)}
        start = sched.start

        def seeded(s):
            start(s)
            sched.cached.update(groups)

        sched.start = seeded




def epoch_means(st) -> dict:
    """Mean response length of each epoch."""
    return {int(e): float(st.length[st.epoch == e].mean()) for e in np.unique(st.epoch)}


def clip_for(spec: str, st, step: int, epoch: int, means: dict) -> int:
    if spec == "stock":
        return STOCK_CLIP
    if spec == "mean":
        return round(means[epoch - 1]) if epoch - 1 in means else STOCK_CLIP
    if spec in ("emean", "emed"):  # of the previous epoch; in epoch 1, of the finished steps
        f = np.mean if spec == "emean" else np.median
        done = st.epoch == epoch - 1
        if not done.any():
            done = st.step < step
        return round(float(f(st.length[done]))) if done.any() else STOCK_CLIP
    if spec == "rmean":
        steps = st.steps
        per_epoch = len(steps) // int(st.epoch.max())
        done = steps[(steps < step) & (steps >= step - per_epoch)]
        if not len(done):
            return STOCK_CLIP
        lo, hi = st.step_slice(int(done[0])).start, st.step_slice(int(done[-1])).stop
        return round(float(st.length[lo:hi].mean()))
    return int(spec)


def context(st, stock, graphs, history: History | None = None) -> dict:
    """What every step's simulation reads: the study, its epoch means, the history, and the step
    costs with the setup's default CUDA graphs (``stock``) and with graphs up to 1,024."""
    return {"study": st, "means": epoch_means(st), "history": history or History(st),
            "stock": stock, "graphs": graphs}


def _init(study_dir, host, source, noise, model="Qwen3-8B"):
    st = lengths.load(study_dir)
    batch = max(1024, int(np.bincount(st.step).max()))  # one engine runs a whole step
    _ctx.update(context(st, step_cost(host, model, max_batch=batch),
                        step_cost(host, model, 1024, max_batch=batch),
                        History(st, noise=noise, source=source)))


def _one(args):
    return simulate_step(_ctx, *args)


def simulate_step(ctx: dict, step: int, kvs, labels) -> list[dict]:
    """One record per (KV pool, label) of ``step`` on one engine."""
    st, H = ctx["study"], ctx["history"]
    s = st.step_slice(step)
    prompts, L = st.prompt[s], st.length[s]
    grp = np.unique(prompts, return_inverse=True)[1]
    P = st.prompt_lens(s, PROMPT_LEN)
    epoch = int(st.epoch[s][0])
    hist, _ = H.prior(prompts, step)
    out = []
    for kv in kvs:
        for label in labels:
            c = parse(label)
            per_request = c["clip"] in ("pmean", "pmax", "true")
            clip = clip_for("mean" if per_request else c["clip"], st, step, epoch, ctx["means"])
            eng = EngineConfig(kv_tokens=kv, clip_new_tokens=clip, max_new_tokens=st.max_len,
                               mixed_chunk=c["mixed"] == "1",
                               evict=c["evict"] == "1", share_batch=c["share"] == "1",
                               keep_prompts=c["keep"] in ("1", "2"),
                               release_prompts=c["keep"] == "2",
                               swap_gbps=None if c["swap"] == "off" else float(c["swap"]),
                               host_kv_gib=None if c["host"] == "all" else float(c["host"]),
                               swap_first=c["resume"] == "first")
            reserve = None
            if c["clip"] == "true":
                reserve = np.maximum(L, 1)
            elif per_request:
                f = np.mean if c["clip"] == "pmean" else np.max
                reserve = np.array([round(f(h)) if len(h) else clip for h in hist])
            cost = ctx["stock"] if c["graphs"] == "stock" else ctx["graphs"]
            if c["kind"] == "default":
                sched = StaticSplit()
                if c["running"] != "all":
                    eng = dataclasses.replace(eng, max_running=int(c["running"]))
            else:
                sched = shadow.make_shadow(
                    eng, H, st, step, float(P.mean()), rank=c["rank"] == "1",
                    cap=None if c["cap"] == "all" else int(c["cap"]),
                    cap_unranked=c["unranked"] == "1", trust=c["check"] == "1",
                    groups=c["gate"] != "sglang",
                    floor=None if c["floor"] == "auto" else int(c["floor"]),
                    exact=c["kind"] == "exact", keep_rank=c["retract"] == "priority",
                    score=c["score"])
                if sched.cap < len(L):  # the cap is SGLang's --max-running-requests
                    eng = dataclasses.replace(eng, max_running=sched.cap)
            sim = Rollout(cost, 1, grp, P, L, engine=eng, reserve=reserve)
            if eng.evict:
                seed_prompts(sim, sched, timed=True)
            res = sim.run(sched)
            out.append({"step": int(step), "epoch": epoch, "kv": kv, "config": label,
                        "clip": clip, "makespan": res["makespan"],
                        "retractions": res["retractions"][0], "prefill": res["prefill"][0],
                        "prefills": res["prefill_steps"][0],
                        "peak": res["peak_batch"][0], "recomputed": res["recomputed_tokens"],
                        "prompt_recomputed": res["prompt_recomputed"],
                        "extend_tokens": res["extend_tokens"],
                        "evicted": res["evicted_prompts"][0]})
            if eng.swap_gbps is not None:
                out[-1].update({k: res[k][0] for k in SWAP_KEYS})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study")
    ap.add_argument("--out", required=True)
    ap.add_argument("--host", default="h200b-tp2", help="step model: configs/step_model/<host>")
    ap.add_argument("--model", default="Qwen3-8B", help="configs/step_model/<host>/<model>.json")
    ap.add_argument("--kvs", default=",".join(map(str, KVS)))
    ap.add_argument("--configs", required=True,
                    help="comma-separated labels, @file with one label per line, or grid:<name>")
    ap.add_argument("--source", default="last", choices=("last", "current"))
    ap.add_argument("--noise", type=float, default=0.0, help="log-normal error on history")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    if args.configs.startswith("grid:"):
        labels = grids()[args.configs[5:]]
    elif args.configs.startswith("@"):
        labels = Path(args.configs[1:]).read_text().split()
    else:
        labels = args.configs.split(",")
    for lab in labels:
        parse(lab)
    st = lengths.load(args.study)
    kvs = [int(k) for k in args.kvs.split(",")]
    t0 = time.time()
    init = (args.study, args.host, args.source, args.noise, args.model)
    _init(*init)  # fill the decode-table caches once
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=init) as ex:
        recs = [r for rs in ex.map(_one, [(int(s), kvs, labels) for s in st.steps], chunksize=1)
                for r in rs]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"meta": {"host": args.host, "model": args.model,
                                                   "kvs": kvs,
                                                   "source": args.source, "noise": args.noise},
                                          "records": recs}))
    print(f"{len(recs)} records in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

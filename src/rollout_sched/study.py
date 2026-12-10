"""Simulate every step of a length study under several schedulers.

Run as ``python -m rollout_sched.study <length_study dir> --out <json>
[--policies default,online,...] [--replicas 1,2,4,8]``. Each record holds the
makespan and counters of one (step, R, policy). ``--bounds`` adds the oracle
policy (the ILP's assignment, longest first) from ``study_bounds`` output.
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from rollout_sched import lengths
from rollout_sched.bound import fit_envelope
from rollout_sched.choose import follow_the_leader
from rollout_sched.cost import h200_tp2_qwen3_8b
from rollout_sched.predict import History
from rollout_sched.sched import Assigned, Planner, StaticSplit, Suspect
from rollout_sched.sim import Rollout

PROMPT_LEN = 100


PARAMS = {"k": 4, "window": 29, "long": 2000, "cap": 256, "refill": 64, "cap_threshold": 0.5,
          "iso_margin": 0.0, "free_batch": 8, "progress": True, "sibling": True}
EXPERTS = ["x:none", "x:cap", "x:iso4", "x:iso8", "x:iso4+cap", "x:iso8+cap"]


def policies(ctx, step, R, prompts, true_len, oracle, prm, names=(), move_cost=0.0):
    """name -> (factory of a fresh scheduler for one rollout, gate decisions)."""
    env, H = ctx["env"], ctx["history"]
    hist, pool = H.prior(prompts, step)
    groups = np.unique(prompts)
    rank = np.argsort(-H.suspicion(groups, step), kind="stable")
    n = len(prompts) // len(groups)

    def rates(k):  # (hit, miss) rate of the top-k suspects over recent steps
        key = (step, k, prm["window"], prm["long"])
        if key not in ctx["hits"]:
            ctx["hits"][key] = H.hit_rate(step, k, prm["window"], prm["long"])
        return ctx["hits"][key]

    # isolate when the suspects hold the straggler more often than a random replica;
    # cap when the first wave rarely misses it (a miss is the only case the cap hurts)
    iso = R > 1 and rates(prm["k"])[0] > 1 / R + prm["iso_margin"]
    per_replica = -(-len(groups) // R) * n
    wave = min(len(groups), R * (prm["cap"] // n))
    cap = prm["cap"] if per_replica > prm["cap"] and rates(wave)[1] < prm["cap_threshold"] else None
    est = {"progress": prm["progress"], "sibling": prm["sibling"]}

    def suspect(isolate=iso, cap_=cap, steal=True):
        return Suspect(env, hist, pool, rank, k=prm["k"], isolate=isolate, cap=cap_,
                       refill=prm["refill"], steal=steal, free_batch=prm["free_batch"],
                       move_cost=move_cost, **est)

    out = {
        "default": (StaticSplit, {}),
        "lpt": (lambda: Planner(env, hist, pool, **est), {}),
        "lpt+mig": (lambda: Planner(env, hist, pool, migrate=True, **est), {}),
        "suspect": (suspect, {"isolate": iso, "cap": cap is not None}),
        "suspect-noiso": (lambda: suspect(isolate=False), {"cap": cap is not None}),
        "suspect-nocap": (lambda: suspect(cap_=None), {"isolate": iso}),
        "suspect-nosteal": (lambda: suspect(steal=False), {"isolate": iso, "cap": cap is not None}),
        "steal": (lambda: suspect(False, None), {}),
        "isolate-always": (lambda: suspect(R > 1, None, False), {}),
        "cap-always": (lambda: suspect(False, prm["cap"] if per_replica > prm["cap"] else None,
                                       False), {}),
        "cap-fcfs": (lambda: Suspect(env, hist, pool, rank, cap=prm["cap"] if per_replica >
                                     prm["cap"] else None, refill=prm["refill"], order=False), {}),
    }
    for name in [n for n in names if n.startswith("x:")]:  # e.g. x:iso4+cap, x:none-nosteal
        parts = name[2:].replace("-nosteal", "").split("+")
        k = next((int(x[3:]) for x in parts if x.startswith("iso")), 0)
        c = prm["cap"] if "cap" in parts and per_replica > prm["cap"] else None
        steal = not name.endswith("-nosteal")
        out[name] = (lambda k=k, c=c, st=steal: Suspect(
            env, hist, pool, rank, k=max(k, 1), isolate=k > 0 and R > 1, cap=c,
            refill=prm["refill"], steal=st, free_batch=prm["free_batch"], move_cost=move_cost,
            **est), {})
    if oracle is not None:
        out["oracle"] = (lambda: Assigned(oracle, priority=true_len), {})
        out["oracle+cap"] = (lambda: Assigned(oracle, priority=true_len, cap=prm["cap"],
                                              refill=prm["refill"]), {})
    return out


_ctx = {}


def _init(study_dir, bounds_path, history_kw):
    st = lengths.load(study_dir)
    cost = h200_tp2_qwen3_8b()
    _ctx.update(study=st, cost=cost, env=fit_envelope(cost), history=History(st, **history_kw),
                hits={}, bounds={})
    if bounds_path:
        for r in json.loads(Path(bounds_path).read_text()):
            if not r["by_group"]:
                _ctx["bounds"][(r["step"], r["R"])] = r


def _one(args):
    step, R, names, prm, move_delay = args
    st = _ctx["study"]
    s = st.step_slice(step)
    prompts = st.prompt[s]
    grp = np.unique(prompts, return_inverse=True)[1]
    L = st.length[s]
    P = np.full(len(L), PROMPT_LEN)
    b = _ctx["bounds"].get((step, R))
    pol = policies(_ctx, step, R, prompts, L, np.array(b["assignment"]) if b else None, prm,
                   names, move_delay)
    out = []
    for name in names:
        if name not in pol:
            continue
        make, gates = pol[name]
        t = time.time()
        sim = Rollout(_ctx["cost"], R, grp, P, L, move_delay=move_delay)
        res = sim.run(make())
        rec = {"step": int(step), "epoch": int(st.epoch[s][0]), "R": R, "policy": name,
               "makespan": res["makespan"], "moves": res["moves"],
               "recomputed": res["recomputed_tokens"], "sim_s": time.time() - t, **gates}
        if b:
            rec["bound"] = b["bound"]
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study")
    ap.add_argument("--out", required=True)
    ap.add_argument("--policies", default="default,lpt,suspect,oracle",
                    help="comma-separated; 'experts' adds " + ",".join(EXPERTS))
    ap.add_argument("--replicas", default="1,2,4,8")
    ap.add_argument("--steps", default="all")
    ap.add_argument("--bounds", default="data/length_study/bounds.json")
    ap.add_argument("--param", action="append", default=[],
                    help=f"key=value overriding {sorted(PARAMS)}")
    ap.add_argument("--noise", type=float, default=0.0, help="log-normal error on history")
    ap.add_argument("--no-rescale", action="store_true", help="do not rescale history for drift")
    ap.add_argument("--move-delay", type=float, default=0.0,
                    help="extra seconds before a moved request restarts")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    prm = dict(PARAMS)
    for kv in args.param:
        k, v = kv.split("=", 1)
        prm[k] = type(PARAMS[k])(v) if not isinstance(PARAMS[k], bool) else v.lower() == "true"
    st = lengths.load(args.study)
    steps = st.steps if args.steps == "all" else np.arange(*map(int, args.steps.split(":")))
    names = [x for n in args.policies.split(",") for x in (EXPERTS if n == "experts" else [n])]
    jobs = [(int(s), R, names, prm, args.move_delay) for R in map(int, args.replicas.split(","))
            for s in steps]
    t0, out = time.time(), []
    bounds = args.bounds if Path(args.bounds).exists() else None
    hist_kw = {"noise": args.noise, "rescale": not args.no_rescale}
    with ProcessPoolExecutor(args.workers, initializer=_init,
                             initargs=(args.study, bounds, hist_kw)) as ex:
        for i, recs in enumerate(ex.map(_one, jobs, chunksize=2)):
            out.extend(recs)
            if i % 200 == 0:
                print(f"{i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    meta = {"params": prm, "noise": args.noise, "rescale": not args.no_rescale,
            "move_delay": args.move_delay}
    Path(args.out).write_text(json.dumps({"meta": meta, "records": out}))
    print(f"done in {time.time() - t0:.0f}s")
    if all(e in names for e in EXPERTS):
        out += follow_the_leader(out, EXPERTS)
    summarize(out)


def summarize(recs):
    """Total rollout time per (R, epoch) and policy, relative to the default."""
    import collections

    tot = collections.defaultdict(float)
    bound = collections.defaultdict(float)
    keys = sorted({(r["R"], r["epoch"]) for r in recs})
    names = list(dict.fromkeys(r["policy"] for r in recs))
    for r in recs:
        tot[(r["R"], r["epoch"], r["policy"])] += r["makespan"]
        if r["policy"] == "default" and "bound" in r:
            bound[(r["R"], r["epoch"])] += r["bound"]
    print("R epoch  default_s  bound  " + "  ".join(names))
    for R, e in keys:
        d = tot[(R, e, "default")]
        cells = "  ".join(f"{tot[(R, e, n)] / d:.3f}" for n in names)
        print(f"{R} {e}  {d:8.1f}  {bound[(R, e)] / d if d else 0:.3f}  {cells}")


if __name__ == "__main__":
    main()

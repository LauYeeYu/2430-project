"""One engine, every step of a length study, at several KV-pool sizes.

Run as ``python -m rollout_sched.study_kv <length_study dir> --out <json> [--kvs ...]
[--policies ...] [--noise 0.5] [--host fasrc-h100-tp2]``; ``--host`` picks the step model
(default ``h200b-tp2``). Each record holds the makespan and counters of one
(step, KV size, policy). Policies (engine in brackets; "fixed" = CUDA graphs up to 1,024 and a
256-token reservation per new request, ``shadow.ENGINE``):

- ``default`` [default]: all 1,024 requests sent at once, SGLang decides (current practice);
- ``default+mixed`` [default + ``--enable-mixed-chunk``];
- ``x:none``, ``x:cap`` [default]: the two experts of ``replay`` (last epoch's ranking; the
  second also keeps at most 256 running, starting groups of 64), which follows the leader;
- ``fixed:all``, ``fixed:rank384`` [fixed]: all at once; ranking with at most 384 running;
- ``known256``, ``fixed:known256`` [default / fixed]: true lengths, longest first, at most 256
  (references, not deployable);
- ``r123`` [default]: ``shadow.make_shadow``, rules R1-R3 on SGLang's default engine (cap 256
  while the ranking holds); with one rule switched off: ``r123:dataset-order`` (R1),
  ``r123:no-cap``, ``r123:always-cap`` (the cap whenever a ranking exists) and
  ``r123:every-step`` (also without a ranking) (R2), ``r123:refill`` (R3); ``r123:cap<N>``
  with another cap; ``r123+mixed`` [default + ``--enable-mixed-chunk``];
- ``shadow`` [fixed]: all four rules (R4: ``shadow.ENGINE`` and graphs up to 1,024; cap 384
  whenever a ranking exists); with one rule switched off: ``shadow:dataset-order`` (R1),
  ``shadow:no-cap`` and ``shadow:cap-always`` (R2: no cap; the cap also without a ranking),
  ``shadow:refill`` (R3: refill freely) and ``shadow:stock`` [default] (R4);
  ``shadow+mixed`` [fixed + ``--enable-mixed-chunk``].
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from rollout_sched import lengths, shadow
from rollout_sched.bound import fit_envelope
from rollout_sched.choose import follow_the_leader
from rollout_sched.cost import qwen3_8b
from rollout_sched.predict import History
from rollout_sched.sched import Assigned, StaticSplit, Suspect
from rollout_sched.sim import EngineConfig, Rollout
from rollout_sched.study import PARAMS, PROMPT_LEN, policies

KVS = (1_709_227, 800_000, 400_000, 200_000, 150_000, 100_000)
POLICIES = ("default", "default+mixed", "x:none", "x:cap", "fixed:all", "fixed:rank384",
            "known256", "fixed:known256", "r123", "r123:dataset-order", "r123:no-cap",
            "r123:always-cap", "r123:every-step", "r123:refill", "r123+mixed", "shadow",
            "shadow:dataset-order", "shadow:no-cap", "shadow:cap-always", "shadow:refill",
            "shadow:stock", "shadow+mixed")
_ctx = {}


def _init(study_dir, noise, host="h200b-tp2", names=POLICIES):
    """Per worker; builds the graphs-1,024 model and the bound's envelope only if needed."""
    st = lengths.load(study_dir)
    cost = qwen3_8b(host)
    fixed = qwen3_8b(host, graphs=shadow.GRAPHS) if any(
        n.startswith(("fixed", "shadow")) and n != "shadow:stock" for n in names) else None
    env = fit_envelope(cost) if any(n in ("x:none", "x:cap", "fixed:rank384") for n in names) \
        else None
    _ctx.update(study=st, cost=cost, fixed=fixed, env=env, history=History(st, noise=noise),
                hits={})


def _one(args):
    step, kvs, names = args
    st, H = _ctx["study"], _ctx["history"]
    s = st.step_slice(step)
    prompts, L = st.prompt[s], st.length[s]
    grp = np.unique(prompts, return_inverse=True)[1]
    P = np.full(len(L), PROMPT_LEN)
    Lc = np.minimum(L, 4096)
    zero = np.zeros(len(L), int)
    pol = policies(_ctx, step, 1, prompts, L, None, PARAMS, ["x:none", "x:cap"])
    hist, pool = H.prior(prompts, step)
    rank = np.argsort(-H.suspicion(np.unique(prompts), step), kind="stable")
    c0, c1, fixed = _ctx["cost"], _ctx["fixed"], shadow.ENGINE

    def r123(**kw):
        return lambda e: shadow.make_shadow(e, H, st, step, PROMPT_LEN, **kw)

    def sh(**kw):
        return r123(**{"cap": shadow.CAP_GRAPHS, "trust": False, **kw})

    runs = {
        "default": (c0, {}, lambda e: StaticSplit()),
        "default+mixed": (c0, {"mixed_chunk": True}, lambda e: StaticSplit()),
        "x:none": (c0, {}, lambda e: pol["x:none"][0]()),
        "x:cap": (c0, {}, lambda e: pol["x:cap"][0]()),
        "fixed:all": (c1, fixed, lambda e: StaticSplit()),
        "fixed:rank384": (c1, fixed, lambda e: Suspect(_ctx["env"], hist, pool, rank, cap=384,
                                                        refill=64)),
        "known256": (c0, {}, lambda e: Assigned(zero, priority=Lc, cap=256, refill=64)),
        "fixed:known256": (c1, fixed, lambda e: Assigned(zero, priority=Lc, cap=256, refill=64)),
        "r123": (c0, {}, r123()),
        "r123:dataset-order": (c0, {}, r123(rank=False)),
        "r123:no-cap": (c0, {}, r123(cap=None)),
        "r123:always-cap": (c0, {}, r123(trust=False)),
        "r123:every-step": (c0, {}, r123(trust=False, cap_unranked=True)),
        "r123:refill": (c0, {}, r123(groups=False)),
        "r123+mixed": (c0, {"mixed_chunk": True}, r123()),
        "shadow": (c1, fixed, sh()),
        "shadow:dataset-order": (c1, fixed, sh(rank=False)),
        "shadow:no-cap": (c1, fixed, sh(cap=None)),
        "shadow:cap-always": (c1, fixed, sh(cap_unranked=True)),
        "shadow:refill": (c1, fixed, sh(groups=False)),
        "shadow:stock": (c0, {}, sh()),
        "shadow+mixed": (c1, {**fixed, "mixed_chunk": True}, sh()),
    }
    runs.update({n: (c0, {}, r123(cap=int(n.removeprefix("r123:cap"))))
                 for n in names if n.startswith("r123:cap")})
    out = []
    for kv in kvs:
        for name in names:
            cost, kw, make = runs[name]
            eng = EngineConfig(kv_tokens=kv, **kw)
            res = Rollout(cost, 1, grp, P, L, engine=eng).run(make(eng))
            out.append({"step": int(step), "epoch": int(st.epoch[s][0]), "R": 1, "kv": kv,
                        "policy": name, "makespan": res["makespan"],
                        "retractions": res["retractions"][0], "prefill": res["prefill"][0],
                        "peak": res["peak_batch"][0], "recomputed": res["recomputed_tokens"]})
    return out


def with_replay(recs):
    """Add ``replay`` (follow the leader between x:none and x:cap) per KV size."""
    out = list(recs)
    for kv in sorted({r["kv"] for r in recs}):
        sub = [r for r in recs if r["kv"] == kv and r["policy"] in ("x:none", "x:cap")]
        if sub:
            out += follow_the_leader(sub, ["x:none", "x:cap"])
    return out


def summarize(recs):
    """Total time relative to ``default`` at the same KV size, epochs 2-6 and epoch 1."""
    names = list(dict.fromkeys(r["policy"] for r in recs))
    tot = {}
    for r in recs:
        key = (r["kv"], r["epoch"] >= 2, r["policy"])
        tot[key] = tot.get(key, 0.0) + r["makespan"]
    print("KV        epochs  " + "  ".join(f"{n[:13]:>13}" for n in names))
    for kv in sorted({r["kv"] for r in recs}, reverse=True):
        for later, label in ((True, "2-6"), (False, "1")):
            d = tot[(kv, later, "default")]
            print(f"{kv:>9} {label:>6}  " + "  ".join(f"{tot[(kv, later, n)] / d:13.3f}"
                                                     for n in names))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study")
    ap.add_argument("--out", required=True)
    ap.add_argument("--kvs", default=",".join(map(str, KVS)))
    ap.add_argument("--policies", default=",".join(POLICIES))
    ap.add_argument("--noise", type=float, default=0.0, help="log-normal error on history")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--host", default="h200b-tp2", help="step model: configs/step_model/<host>")
    args = ap.parse_args()
    st = lengths.load(args.study)
    kvs = [int(k) for k in args.kvs.split(",")]
    names = args.policies.split(",")
    t0 = time.time()
    _init(args.study, args.noise, args.host, names)  # fill the decode-table caches once
    with ProcessPoolExecutor(args.workers, initializer=_init,
                             initargs=(args.study, args.noise, args.host, names)) as ex:
        recs = [r for rs in ex.map(_one, [(int(s), kvs, names) for s in st.steps], chunksize=1)
                for r in rs]
    recs = with_replay(recs)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"meta": {"noise": args.noise, "kvs": kvs,
                                                   "host": args.host},
                                          "records": recs}))
    print(f"done in {time.time() - t0:.0f}s")
    summarize(recs)


if __name__ == "__main__":
    main()

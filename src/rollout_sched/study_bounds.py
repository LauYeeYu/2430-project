"""ILP lower bounds (``bound.ilp_bound``) for every step of a length study.

Run as ``python -m rollout_sched.study_bounds <length_study dir> --out <json> [--host h200b-tp2]
[--model Qwen3-8B] [--graphs 1024] [--items group]`` (on a machine with Gurobi; HiGHS otherwise).
``--host`` and ``--model`` pick each replica's step model, ``--graphs`` bounds an engine with
decode CUDA graphs up to that batch size instead of SGLang's default, and ``--items`` bounds
placements of whole groups (as our design and every RL framework place them), of single
requests, or both. Prompts have the study's own lengths if it has them, else ``PROMPT_LEN``
tokens. Writes, per (step, R, item kind), the proven bound, the best assignment's objective and
the assignment itself.
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from rollout_sched import lengths
from rollout_sched.bound import fit_envelope, ilp_bound
from rollout_sched.cost import step_cost

PROMPT_LEN = 100  # GSM8K questions are ~60 tokens with Qwen3's tokenizer, plus a template

_ctx = {}


def _init(study_dir, graphs=None, host="h200b-tp2", model="Qwen3-8B"):
    _ctx["study"] = lengths.load(study_dir)
    _ctx["env"] = fit_envelope(step_cost(host, model, graphs))


def _one(args):
    step, R, by_group, time_limit, threads = args
    st, env = _ctx["study"], _ctx["env"]
    s = st.step_slice(step)
    grp = np.unique(st.prompt[s], return_inverse=True)[1]
    res = ilp_bound(env, st.length[s], grp, st.prompt_lens(s, PROMPT_LEN), R, by_group=by_group,
                    time_limit=time_limit, threads=threads)
    return {"step": int(step), "R": R, "by_group": by_group, "bound": res.bound,
            "objective": res.objective, "status": res.status, "seconds": res.seconds,
            "assignment": res.assignment.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study")
    ap.add_argument("--out", required=True)
    ap.add_argument("--replicas", default="1,2,4,8")
    ap.add_argument("--steps", default="all", help="'all' or e.g. 0:58")
    ap.add_argument("--time-limit", type=float, default=120.0)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--graphs", type=int, default=None, help="largest CUDA-graph decode batch")
    ap.add_argument("--host", default="h200b-tp2", help="step model of each replica")
    ap.add_argument("--model", default="Qwen3-8B", help="configs/step_model/<host>/<model>.json")
    ap.add_argument("--items", default="both", choices=("group", "request", "both"))
    args = ap.parse_args()

    st = lengths.load(args.study)
    steps = st.steps if args.steps == "all" else np.arange(*map(int, args.steps.split(":")))
    jobs = [(int(s), R, g, args.time_limit, args.threads) for R in map(int, args.replicas.split(","))
            for g in {"group": (True,), "request": (False,), "both": (False, True)}[args.items]
            for s in steps]
    out, t0 = [], time.time()
    with ProcessPoolExecutor(args.workers, initializer=_init,
                             initargs=(args.study, args.graphs, args.host, args.model)) as ex:
        for i, r in enumerate(ex.map(_one, jobs, chunksize=1)):
            out.append(r)
            if i % 50 == 0:
                print(f"{i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out))
    slow = [r for r in out if r["status"] != "optimal"]
    print(f"done in {time.time() - t0:.0f}s; not optimal: {len(slow)}")


if __name__ == "__main__":
    main()

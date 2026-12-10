"""Replay steps of an RL length trace through a real SGLang engine, under one policy.

Each step is the RL run's rollout batch: its prompts x 8 samples, 1,024 requests. The trace has
no prompt text, so a prompt is ``PROMPT_LEN`` random token ids seeded by its number (the same
for its samples, so the radix cache shares it as in RL), even where the study records its
prompts' lengths. Every request keeps the run's sampling params (``max_new_tokens`` = the
study's response limit, 4,096 for Qwen3-8B; temperature 1.0) and ends at its recorded length
through a
custom logit processor (``length_force``). A step is sent as one ``generate`` call, which SGLang
delivers to the scheduler as one message, so the whole step is queued before anything starts
(the ``start`` events of ``replay_patch`` record it).

Before a step is timed, its prompts are prefilled once each (``max_new_tokens=0``, as SGLang's
own ``n > 1`` sampling does), and the simulation starts with every prompt cached. Otherwise the
two would differ: SGLang matches a request only against the radix cache, so samples of a prompt
admitted in the same prefill each compute the whole prompt (about 2 s more prefill per step by
the h200b step model), while the simulator computes it once. Under memory pressure SGLang may
still evict a cached prompt before its group runs; ``prompt_extend_tokens`` (the prefill tokens
of requests with no output yet; the number of requests when every prompt hits) shows it, and
the simulator models it (``sim.EngineConfig.evict``).

A policy is a config label of ``study_settings`` (``default/clip=.../graphs=...``,
``ours/cap=.../floor=.../clip=.../check=.../retract=...``, ``exact/...``), realized as:

- R1 order: each request's priority from ``shadow.make_shadow``'s admission order (earlier =
  higher), with ``--enable-priority-scheduling`` (higher values first) and
  ``--disable-priority-preemption``;
- R2 cap: ``--max-running-requests`` (``unranked=1``: also in steps without a ranking);
  ``default/.../running=<n>`` sets it for SGLang's default, as Miles does (512);
- R3 admission batches: the ``floor`` gate of ``replay_patch`` (what ``--min-free-slots-delay``
  does, plus holding while memory limits admission; that server arg itself stays off);
  ``gate=sglang`` sends no floor, so SGLang admits whatever fits;
- R4 engine settings: ``SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION`` (read when SGLang's scheduler
  process imports ``schedule_policy``, so it is set before the engine starts),
  ``--cuda-graph-max-bs-decode`` and ``--retraction-policy priority``;
- ``keep=1`` (either kind): ``--radix-eviction-policy priority``, with the step's prompts
  prefilled at ``PROMPT_PRIORITY``, above every request's priority, so that SGLang evicts
  finished responses before any prompt (``sim.EngineConfig.keep_prompts``);
- KV pool: ``--max-total-tokens``.

Several data-parallel replicas (``--replicas R --replica i``) run fixed placements only, so the
replicas never interact and each replica's share of a step replays on its own; a step of the
fleet takes as long as its slowest replica. ``default/...`` runs ``sched.StaticSplit``'s block i;
``fleet/split=<dataset|deal>/light=<k>/cap=<n|all>/queue=0/clip=mean/...`` runs
``fleet.Fleet``'s placement (labels of ``study_replicas``, with its defaults: ``score=max_all``,
``keep=1``; ``rank``, ``floor``, ``unranked`` and ``gate`` as for ``ours``), each replica with our
design on its share (``plan``, through ``fleet.label_plan``).

Server args are fixed per launch, so one launch runs a list of steps that resolve to the same
settings (e.g. ``clip=mean`` changes per epoch: one launch per epoch). ``default`` sends the
requests in dataset order (prompt number, as ``sched.StaticSplit``); ``ours`` in admission order.
The KV pool is pinned (``--kv``) so that every policy runs with the same one. Unless
``mem_fraction_static`` is set, SGLang reserves 2 MiB per unit of the largest decode CUDA-graph
batch size before it sizes its own pool, so a larger graph limit leaves less: 803,423 -> 793,288
tokens on one H200 and 1,709,227 -> 1,689,045 on two, for graphs up to 1,024.

Known differences between SGLang's admission and the simulator's (``sim.Rollout._admit``,
``shadow.Shadow._fit``); they arise only when memory is short (re-prefills of retracted
requests, holds for memory):

- a request that does not fit the rest of the prefill chunk: SGLang admits part of it (a
  chunked prefill); the simulator stops before it, and ``Shadow`` then holds;
- a re-admitted request reserves ``min(max_new_tokens, clip)`` in SGLang, whatever it has
  generated; in the simulator the tokens it still may generate (both fit-check the latter);
- the gate's probe matches the first ``floor`` waiting requests against the radix cache, which
  keeps their prompts from being evicted; the simulator models only SGLang's own matches;
- while the gate holds, SGLang re-admits retracted requests in priority order, the simulator
  in retraction order; after a memory hold the gate is asked again only once a request ends
  or is retracted, ``Shadow`` at every step (SGLang's reservation ratio decays meanwhile).

Run on a GPU (``scripts/replay_runs.sh``) as ``python -m rollout_sched.perf.replay_run run
<length_study dir> --model-path ... --config <label> --steps 60-62 --host h200b --kv ...
--out-dir ...``:
one JSON line per step in ``<out-dir>/runs.jsonl``, with the step trace of ``engine_trace`` and
the event log of ``replay_patch`` next to it. ``python -m rollout_sched.perf.replay_run compare
<length_study dir> <runs.jsonl> ...`` simulates the same steps with the same settings
(``sim.Rollout`` with the host's step model) and prints real against simulated times.
"""

import argparse
import collections
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from rollout_sched import lengths, shadow
from rollout_sched.predict import History
from rollout_sched.sched import StaticSplit
from rollout_sched.sim import EngineConfig, Rollout
from rollout_sched.study import PROMPT_LEN
from rollout_sched.study_settings import STOCK_CLIP, clip_for, epoch_means, parse, seed_prompts

MAX_NEW = 4096  # the Qwen3-8B run's response limit; a study's own is st.max_len
VOCAB = 10000  # prompt token ids are drawn from [0, VOCAB)
NEVER = -1  # length_force.NEVER: the request runs into max_new_tokens
PROMPT_PRIORITY = 2**30  # above any request's priority (at most the requests per step, +1)
DEFAULT = "default/clip=stock/graphs=stock"  # SGLang as RL frameworks run it
KEYS = {"default": {"clip", "graphs", "keep", "running"},
        "ours": {"cap", "floor", "clip", "check", "retract", "rank", "graphs", "score", "keep",
                 "unranked", "gate"}}
KEYS["exact"] = KEYS["ours"]
KEYS["fleet"] = {"split", "light", "lights", "cap", "queue", "clip", "graphs", "score", "keep",
                 "rank", "floor", "unranked", "gate"}


def parse_label(label: str) -> dict:
    """``study_settings.parse``, or ``study_replicas.parse`` for ``fleet/...`` labels (plus the
    one-engine keys that it leaves out)."""
    if label.split("/", 1)[0] != "fleet":
        return parse(label)
    from rollout_sched.study_replicas import parse as parse_fleet

    out = {"floor": "auto", "check": "0", "retract": "length", "rank": "1", "mixed": "0",
           "share": "0"}
    out.update(parse_fleet(label))
    return out


def prompt_tokens(prompt: int, n: int = PROMPT_LEN) -> list[int]:
    """The token ids that stand for prompt number ``prompt``."""
    return np.random.default_rng(int(prompt)).integers(0, VOCAB, n).tolist()


def parse_steps(spec: str) -> list[int]:
    """``"60-62,120"`` -> [60, 61, 62, 120]."""
    out = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out += range(int(lo), int(hi or lo) + 1)
    return out


def priorities(order: np.ndarray) -> np.ndarray:
    """Per request, its priority for SGLang (higher runs first): n for the first in ``order``,
    1 for the last."""
    order = np.asarray(order)
    out = np.empty(len(order), dtype=np.int64)
    out[order] = np.arange(len(order), 0, -1)
    return out


def scheduler_for(c: dict, eng: EngineConfig, history: History, st, step: int):
    """The simulator's scheduler for config ``c`` (``study_settings.parse``), as in
    ``study_settings``."""
    if c["kind"] == "default":
        return StaticSplit()
    return shadow.make_shadow(
        eng, history, st, step, PROMPT_LEN, rank=c["rank"] == "1",
        cap=None if c["cap"] == "all" else int(c["cap"]), cap_unranked=c["unranked"] == "1",
        trust=c["check"] == "1", groups=c["gate"] != "sglang",
        floor=None if c["floor"] == "auto" else int(c["floor"]), exact=c["kind"] == "exact",
        keep_rank=c["retract"] == "priority", score=c["score"])


def plan(c: dict, eng: EngineConfig, history: History, st, step: int, replicas: int = 1,
         replica: int = 0):
    """What one replica runs of ``step``: its requests, as indices into the step in the order
    they are sent, and the simulator's scheduler for them (over indices into those requests;
    ``None`` for SGLang's default, all sent at once). One replica runs the whole step."""
    from rollout_sched.fleet import label_plan, replica_rows

    s = st.step_slice(step)
    prompts = st.prompt[s]
    if c["kind"] != "fleet" and replicas == 1:
        sched = scheduler_for(c, eng, history, st, step)
        return np.arange(len(prompts)), None if c["kind"] == "default" else sched
    if c["kind"] == "default":
        return replica_rows(prompts, "default", replicas, replica), None
    if c["kind"] != "fleet":
        raise ValueError(f"{c['kind']}: several replicas run default/... or fleet/... labels")
    if c["queue"] != "0":
        raise ValueError("the real engine runs fixed placements only (queue=0)")
    if c["split"] not in ("dataset", "deal"):
        raise ValueError(f"split={c['split']}: dataset or deal")
    order, cap, light, floor = label_plan(c, history, prompts, step, eng, PROMPT_LEN)
    rows = replica_rows(prompts, "fleet", replicas, replica, order, c["split"], light,
                        int(c["lights"]))
    n = len(rows)
    return rows, shadow.Shadow(np.arange(n), n if cap is None else cap, floor,
                               c["gate"] != "sglang")


@dataclass(frozen=True)
class Launch:
    """The settings one engine launch fixes for a config label."""

    label: str
    kind: str  # default | ours | exact
    clip: int  # SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION
    cap: int | None  # --max-running-requests (None: SGLang's default, no cap; ``running``)
    graphs: int | None  # --cuda-graph-max-bs-decode (None: SGLang's default)
    retract: str  # --retraction-policy
    keep: bool = False  # --radix-eviction-policy priority, prompts above every request

    def server_args(self) -> dict:
        out = {"enable_custom_logit_processor": True}
        if self.keep:
            out["radix_eviction_policy"] = "priority"
        if self.graphs is not None:
            out["cuda_graph_max_bs_decode"] = self.graphs
        if self.cap is not None:
            out["max_running_requests"] = self.cap
        if self.kind != "default":
            out.update(enable_priority_scheduling=True, disable_priority_preemption=True)
            if self.retract != "length":
                out["retraction_policy"] = self.retract
        return out

    def env(self) -> dict:
        return {} if self.clip == STOCK_CLIP else {
            "SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION": str(self.clip)}


def resolve(label: str, st, history: History, steps: list[int], replicas: int = 1,
            replica: int = 0) -> Launch:
    """The launch settings of ``label`` for ``steps`` (on ``replica`` of ``replicas``); they
    must agree on every setting."""
    c = parse_label(label)
    if c["kind"] not in KEYS:
        raise ValueError(f"{label}: unknown kind {c['kind']!r}")
    extra = {p.split("=", 1)[0] for p in label.split("/")[1:]} - KEYS[c["kind"]]
    if extra:
        raise ValueError(f"{label}: {sorted(extra)} do not apply to {c['kind']}")
    if not c["clip"].isdigit() and c["clip"] not in ("stock", "mean", "rmean"):
        raise ValueError(f"{label}: clip={c['clip']} needs a clip per request (patched SGLang)")
    means = epoch_means(st)
    clips, caps, sizes = set(), set(), set()
    for s in steps:
        sl = st.step_slice(s)
        if sl.stop == sl.start:
            raise ValueError(f"step {s} is not in the trace")
        clip = clip_for(c["clip"], st, s, int(st.epoch[sl][0]), means)
        clips.add(clip)
        rows, sched = plan(c, EngineConfig(clip_new_tokens=clip, max_new_tokens=st.max_len),
                           history, st, s, replicas, replica)
        sizes.add(len(rows))
        if sched is not None:  # the cap does not depend on the KV pool
            caps.add(sched.cap)
        elif c.get("running", "all") != "all":
            caps.add(int(c["running"]))
    for name, vals in (("clip", clips), ("cap", caps), ("requests per step", sizes)):
        if len(vals) > 1:
            raise ValueError(f"{label}: the steps need different {name} {sorted(vals)}; "
                             "launch them separately (e.g. one epoch per launch)")
    n = sizes.pop()
    cap = caps.pop() if caps else None
    cap = cap if cap is not None and cap < n else None
    graphs = None if c["graphs"] == "stock" else n if c["graphs"] == "all" else int(c["graphs"])
    if graphs is not None and cap is not None:
        graphs = min(graphs, cap)  # no larger batch runs; SGLang would reserve memory for it
    return Launch(label, c["kind"], clips.pop(), cap, graphs, c["retract"], c["keep"] == "1")


def step_requests(st, step: int, sched=None, max_new: int = MAX_NEW, rows=None):
    """The requests of ``step`` (or its ``rows``, a replica's share, see ``plan``) in the order
    they are sent: (input ids, sampling params, rids, target lengths). With a ``shadow.Shadow``
    they go in its admission order and carry its priorities and floor; without one, in dataset
    order and stock."""
    s = st.step_slice(step)
    rows = np.arange(s.stop - s.start) if rows is None else np.asarray(rows)
    prompts, samples = st.prompt[s][rows], st.sample[s][rows]
    L = np.minimum(st.length[s][rows], max_new)
    if sched is None:
        send, prio = np.arange(len(L)), None
    else:
        send, prio = np.asarray(sched.order), priorities(sched.order)
    tokens = {int(p): prompt_tokens(p) for p in np.unique(prompts)}
    input_ids, params, rids = [], [], []
    for r in send:
        p = {"target": int(L[r]) if L[r] < max_new else NEVER}
        if prio is not None:
            p["priority"] = int(prio[r])
            if sched.groups:
                p["floor"] = int(sched.floor)
        input_ids.append(tokens[int(prompts[r])])
        params.append({"max_new_tokens": max_new, "temperature": 1.0, "top_p": 1.0,
                       "custom_params": p})
        rids.append(f"s{step}_p{prompts[r]}_k{samples[r]}")
    return input_ids, params, rids, L[send].tolist()


def trace_stats(recs: list[dict], t0: float, t1: float, prompt: int = PROMPT_LEN) -> dict:
    """Counters of the engine steps launched in [t0, t1] (``engine_trace`` records);
    ``prompt_extend_tokens``: prefill tokens of requests without output (context <= ``prompt``)."""
    w = [r for r in recs if t0 <= r["wall_launch"] <= t1]
    ext = [r for r in w if r["mode"] == "extend"]
    dec = [r for r in w if r["mode"] == "decode"]
    out = {"extend_steps": len(ext), "decode_steps": len(dec),
           "extend_tokens": int(sum(sum(r["extend"]) for r in ext)),
           "prompt_extend_tokens": int(sum(e for r in ext for c, e in zip(r["prefix"], r["extend"])
                                           if c + e <= prompt)),
           "peak_batch": max((len(r["extend"]) for r in dec), default=0),
           "decode_graph_steps": sum(bool(r.get("graph")) for r in dec)}
    if w:
        end = max(r.get("gpu_sample_end", r.get("gpu_fwd_end", 0.0)) for r in w)
        out["engine_s"] = (end - min(r["gpu_start"] for r in w)) / 1e3
        out["extend_s"] = sum(r["gpu_fwd_end"] - r["gpu_start"] for r in ext) / 1e3
    return out


def event_stats(events: list[dict], t0: float, t1: float) -> dict:
    """Counters of the ``replay_patch`` events of a step sent at ``t0`` whose idle event is at
    ``t1``; ``holds`` from that idle event and the last one before ``t0``."""
    w = [e for e in events if t0 <= e["wall"] <= t1]
    before = [e["holds"] for e in events if e["event"] == "idle" and e["wall"] < t0]
    end = [e["holds"] for e in w if e["event"] == "idle"]
    retracts = [e for e in w if e["event"] == "retract"]
    return {"retractions": sum(e["n"] for e in retracts), "retract_events": len(retracts),
            "start_waiting": [e["waiting"] for e in w if e["event"] == "start"],
            "holds": end[-1] - (before[-1] if before else 0) if end else None}


class _Tail:
    """JSON lines that another process appends to a file; ``keep=False`` returns each line once
    (step traces are large)."""

    def __init__(self, path: Path, keep: bool = True):
        self.path, self.pos, self.keep, self.lines = path, 0, keep, []

    def read(self) -> list[dict]:
        new = []
        if self.path.exists():
            with open(self.path) as f:
                f.seek(self.pos)
                chunk = f.read()
            done = chunk[: chunk.rfind("\n") + 1]  # a partial last line waits for the next read
            self.pos += len(done)
            new = [json.loads(x) for x in done.splitlines() if x]
        if not self.keep:
            return new
        self.lines += new
        return self.lines

    def wait(self, pred, what: str, timeout: float = 60.0) -> dict:
        """The first line with ``pred`` (polling); raises after ``timeout`` seconds."""
        t_end = time.monotonic() + timeout
        while True:
            hit = next((x for x in self.read() if pred(x)), None)
            if hit is not None:
                return hit
            if time.monotonic() > t_end:
                raise RuntimeError(f"no {what} in {self.path} after {timeout:.0f} s")
            time.sleep(0.05)

    def after(self, event: str, t: float) -> dict:
        """The first ``event`` logged after ``t``."""
        return self.wait(lambda e: e["event"] == event and e["wall"] > t, f"{event} event")


def _flush(engine) -> None:
    out = engine.flush_cache()
    if not getattr(out, "success", True):
        raise RuntimeError(f"flush_cache failed: {getattr(out, 'message', out)}")


def _prefill_prompts(engine, input_ids: list[list[int]], priority: int | None = None) -> None:
    """Put each distinct prompt into the radix cache with a prefill-only request (at
    ``priority``, through ``replay_patch``)."""
    unique = list({tuple(x): x for x in input_ids}.values())
    params = {"max_new_tokens": 0}
    if priority is not None:
        params["custom_params"] = {"priority": priority}
    engine.generate(input_ids=unique, sampling_params=params)


def _warm_up(engine, proc: str, n: int = 256) -> None:
    """Kernels, the logit processor and a full prefill chunk, outside the timed window."""
    targets = [16 + i % 32 for i in range(n)]
    out = engine.generate(
        input_ids=[prompt_tokens(10**6 + i) for i in range(n)],
        sampling_params=[{"max_new_tokens": 64, "temperature": 1.0,
                          "custom_params": {"target": t}} for t in targets],
        custom_logit_processor=[proc] * n)
    got = [o["meta_info"]["completion_tokens"] for o in out]
    if got != targets:
        bad = [(g, t) for g, t in zip(got, targets) if g != t][:5]
        raise RuntimeError(f"warm-up: lengths not forced (got, want): {bad}")


def run(args) -> list[dict]:
    from rollout_sched.perf.engine_run import parse_server_arg

    st = lengths.load(args.study)
    history = History(st)
    steps = parse_steps(args.steps)
    R, rep = args.replicas, args.replica
    if not 0 <= rep < R:
        raise ValueError(f"replica {rep} of {R}")
    launch = resolve(args.config, st, history, steps, R, rep)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{steps[0]}-{steps[-1]}"
    trace_path, events_path = out_dir / f"trace_{tag}.jsonl", out_dir / f"events_{tag}.jsonl"
    trace_path.unlink(missing_ok=True)
    events_path.unlink(missing_ok=True)
    server = {"tp_size": args.tp, **launch.server_args(), "max_total_tokens": args.kv,
              **dict(parse_server_arg(s) for s in args.server_arg)}
    if args.dry_run:  # what would run, with the KV pool of --kv
        eng = EngineConfig(kv_tokens=args.kv, clip_new_tokens=launch.clip,
                           max_new_tokens=st.max_len)
        print(json.dumps({"launch": asdict(launch), "server_args": server, "env": launch.env()}))
        for step in steps:
            rows, sched = plan(parse_label(args.config), eng, history, st, step, R, rep)
            _, params, rids, _ = step_requests(st, step, sched, max_new=st.max_len, rows=rows)
            print(f"step {step}: {len(rids)} requests, first {rids[0]}, custom_params "
                  f"{params[0]['custom_params']}, cap {getattr(sched, 'cap', None)}")
        return []
    from rollout_sched.perf import replay_patch

    os.environ.update(launch.env())  # before the scheduler process starts (and imports SGLang)
    os.environ[replay_patch.EVENTS_ENV] = str(events_path)
    from rollout_sched.perf.engine_trace import TracedEngine
    from rollout_sched.perf.length_force import ForceLength

    engine = TracedEngine(trace_path=str(trace_path), model_path=args.model_path, **server)
    proc = ForceLength.to_str()
    trace, events = _Tail(trace_path, keep=False), _Tail(events_path)
    recs = []
    try:
        t_warm = time.perf_counter()
        _warm_up(engine, proc)
        cfg = events.wait(lambda e: e["event"] == "config", "config event")
        events.after("idle", t_warm)  # the warm-up is done (its trace flushed) before step 1
        if cfg.get("clip_max_new_tokens") != launch.clip:
            raise RuntimeError(f"SGLang clips at {cfg.get('clip_max_new_tokens')}, "
                               f"not {launch.clip}")
        if launch.cap is not None and cfg["max_running_requests"] != launch.cap:
            raise RuntimeError(f"SGLang runs up to {cfg['max_running_requests']} requests, "
                               f"not {launch.cap}")
        eng = EngineConfig(kv_tokens=cfg["max_total_num_tokens"], clip_new_tokens=launch.clip,
                           max_new_tokens=st.max_len, chunk_tokens=cfg["chunked_prefill_size"],
                           max_running=cfg["max_running_requests"])
        c = parse_label(args.config)
        for step in steps:
            rows, sched = plan(c, eng, history, st, step, R, rep)
            if sched is not None and sched.cap < len(sched.order) and sched.cap != launch.cap:
                raise RuntimeError(f"step {step}: cap {sched.cap}, launched with {launch.cap}")
            input_ids, params, rids, targets = step_requests(st, step, sched, max_new=st.max_len,
                                                             rows=rows)
            _flush(engine)
            t_pre = time.perf_counter()
            _prefill_prompts(engine, input_ids, PROMPT_PRIORITY if launch.keep else None)
            events.after("idle", t_pre)
            t0 = time.perf_counter()
            outs = engine.generate(input_ids=input_ids, sampling_params=params, rid=rids,
                                   custom_logit_processor=[proc] * len(rids))
            t1 = time.perf_counter()
            # the engine goes idle (and flushes the trace) once the step is done
            t_idle = events.after("idle", events.after("start", t0)["wall"])["wall"]
            got = [o["meta_info"]["completion_tokens"] for o in outs]
            bad = [(r, g, t) for r, g, t in zip(rids, got, targets) if g != t]
            reasons = collections.Counter(
                (o["meta_info"].get("finish_reason") or {}).get("type") for o in outs)
            nret = [o["meta_info"].get("num_retractions") or 0 for o in outs]
            rec = {"step": step, "epoch": int(st.epoch[st.step_slice(step)][0]),
                   "config": args.config, "policy": launch.kind, "host": args.host,
                   "model": Path(args.model_path).name, "tp": args.tp,
                   "replicas": R, "replica": rep, "launch": asdict(launch),
                   "floor": None if sched is None or not sched.groups else int(sched.floor),
                   "engine": {k: v for k, v in cfg.items() if k not in ("event", "wall")},
                   "server_args": server, "env": launch.env(), "n_requests": len(rids),
                   "output_tokens": int(sum(got)), "lengths_match": not bad,
                   "mismatches": len(bad), "mismatch_examples": bad[:5],
                   "finish_reasons": dict(reasons), "retracted_requests": sum(n > 0 for n in nret),
                   "request_retractions": int(sum(nret)), "wall_s": t1 - t0, "t_start": t0,
                   "t_end": t1, **trace_stats(trace.read(), t0, t_idle),
                   **event_stats(events.read(), t0, t_idle)}
            recs.append(rec)
            with open(out_dir / "runs.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"step {step} (epoch {rec['epoch']}) {args.config}: {rec['wall_s']:.2f} s, "
                  f"{rec['extend_steps']} prefills, peak {rec['peak_batch']}, "
                  f"{rec['retractions']} retracted, lengths match: {rec['lengths_match']}, "
                  f"waiting at start: {rec['start_waiting'][:1]}", flush=True)
    finally:
        engine.shutdown()
    return recs


def simulate(st, history: History, rec: dict, costs: dict | None = None) -> dict:
    """The simulator's run of a replayed step with the same settings and KV pool."""
    from rollout_sched.cost import step_cost

    c, step, launch = parse_label(rec["config"]), rec["step"], rec["launch"]
    e = rec["engine"]
    eng = EngineConfig(kv_tokens=e["max_total_num_tokens"], clip_new_tokens=launch["clip"],
                       max_new_tokens=st.max_len, chunk_tokens=e["chunked_prefill_size"],
                       max_running=e["max_running_requests"],
                       keep_prompts=c["keep"] in ("1", "2"), release_prompts=c["keep"] == "2")
    key = (rec["host"], rec["model"], launch["graphs"])
    costs = {} if costs is None else costs
    if key not in costs:
        costs[key] = step_cost(*key)
    s = st.step_slice(step)
    rows, sched = plan(c, eng, history, st, step, rec.get("replicas", 1), rec.get("replica", 0))
    L = st.length[s][rows]
    sim = Rollout(costs[key], 1, np.unique(st.prompt[s][rows], return_inverse=True)[1],
                  np.full(len(L), PROMPT_LEN), L, engine=eng)
    sim.trace = []
    sched = StaticSplit() if sched is None else sched
    seed_prompts(sim, sched)  # as ``run`` prefills the prompts before it times a step
    res = sim.run(sched)
    return {"sim_s": res["makespan"], "sim_extend_steps": sum(t[3] == "prefill"
                                                              for t in sim.trace),
            "sim_extend_tokens": res["extend_tokens"],
            "sim_prompt_recomputed": res["prompt_recomputed"],
            "sim_evicted": res["evicted_prompts"][0],
            "sim_decode_steps": res["decode_steps"][0], "sim_peak_batch": res["peak_batch"][0],
            "sim_retractions": res["retractions"][0],
            "sim_graph_bs": list(costs[key].eng.decode_capture_bs)}


def problem(rec: dict) -> str:
    """Why a replayed step does not count ("" if it does)."""
    if not rec["lengths_match"]:
        return f"{rec['mismatches']} responses missed their lengths"
    if rec["start_waiting"][:1] != [rec["n_requests"]]:
        return f"{rec['start_waiting'][:1]} of {rec['n_requests']} waiting at the first prefill"
    return ""


def compare(st, recs: list[dict]) -> list[dict]:
    """Print real against simulated time per step and in total (steps grouped by host, model,
    requested KV pool and config); the rows, with the simulation."""
    history, costs = History(st), {}
    rows = [{**r, **simulate(st, history, r, costs), "problem": problem(r)} for r in recs]
    print(f"{'config':48s} {'pool':>7s} {'step':>4s} {'ep':>2s} {'wall':>6s} {'engine':>6s} "
          f"{'sim':>6s} {'sim/eng':>7s} {'prefills':>9s} {'prefill ktok':>13s} {'peak':>9s} "
          f"{'retracted':>11s}")
    for r in rows:
        eng_s = r.get("engine_s", r["wall_s"])
        print(f"{r['config'][:48]:48s} {r['engine']['max_total_num_tokens']:7d} {r['step']:4d} "
              f"{r['epoch']:2d} {r['wall_s']:6.2f} {eng_s:6.2f} {r['sim_s']:6.2f} "
              f"{r['sim_s'] / eng_s:7.3f} "
              f"{r['extend_steps']:4d}/{r['sim_extend_steps']:<4d} "
              f"{r['extend_tokens'] / 1e3:6.1f}/{r['sim_extend_tokens'] / 1e3:<6.1f} "
              f"{r['peak_batch']:4d}/{r['sim_peak_batch']:<4d} "
              f"{r['retractions']:5d}/{r['sim_retractions']:<5d}"
              + (f"  skipped: {r['problem']}" if r["problem"] else ""))
    by = collections.defaultdict(dict)
    for r in rows:
        if r["problem"]:
            continue
        kv = r["server_args"].get("max_total_tokens")
        rep = f" [replica {r['replica']} of {r['replicas']}]" if r.get("replicas", 1) > 1 else ""
        by[(r["host"], r["model"], kv, r["config"] + rep)][r["step"]] = r
    pools, graphs = collections.defaultdict(set), set()
    for r in rows:
        pools[(r["host"], r["model"], r["server_args"].get("max_total_tokens"))].add(
            r["engine"]["max_total_num_tokens"])
        real = set(r["engine"].get("decode_graph_bs") or [])
        if real and real != set(r["sim_graph_bs"]):
            graphs.add((r["config"], tuple(sorted(real - set(r["sim_graph_bs"]))),
                        tuple(sorted(set(r["sim_graph_bs"]) - real))))
    for (host, model, kv), got in pools.items():
        if len(got) > 1:
            print(f"warning: {host} {model} KV {kv}: the launches got different pools "
                  f"{sorted(got)}; pass a KV every launch can hold")
    for cfg, real, sim in sorted(graphs):
        print(f"warning: {cfg}: decode CUDA graphs of batch sizes {list(real)} in SGLang only, "
              f"{list(sim)} in the step model only")
    print("\ntotals (real engine / simulated; relative to the default config on common steps)")
    for (host, model, kv, cfg), rs in by.items():
        real = sum(r.get("engine_s", r["wall_s"]) for r in rs.values())
        sim = sum(r["sim_s"] for r in rs.values())
        line = f"{host} {model} KV {kv} {cfg}: {len(rs)} steps, {real:.1f} s / {sim:.1f} s"
        rep = cfg[cfg.find(" [replica"):] if " [replica" in cfg else ""
        bases = {c.removesuffix(rep): v for (h, m, k, c), v in by.items()
                 if (h, m, k) == (host, model, kv) and c.startswith("default") and c != cfg
                 and (c.endswith(rep) if rep else " [replica" not in c)}
        base = bases.get(DEFAULT, next(iter(bases.values()), None))
        common = sorted(set(rs) & set(base or {}))
        if common:
            rr = sum(rs[s].get("engine_s", rs[s]["wall_s"]) for s in common) / sum(
                base[s].get("engine_s", base[s]["wall_s"]) for s in common)
            rsim = sum(rs[s]["sim_s"] for s in common) / sum(base[s]["sim_s"] for s in common)
            line += f"; vs default: real {rr:.3f}, sim {rsim:.3f} ({len(common)} steps)"
        print(line)
    skipped = sum(bool(r["problem"]) for r in rows)
    if skipped:
        print(f"{skipped} steps skipped (marked above)")
    return rows


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="replay steps on a real engine (GPU)")
    r.add_argument("study", help="length_study directory")
    r.add_argument("--model-path", required=True)
    r.add_argument("--config", required=True, help="study_settings label")
    r.add_argument("--steps", required=True, help="e.g. 60-62,120")
    r.add_argument("--out-dir", required=True)
    r.add_argument("--host", required=True,
                   help="host tag of the step model for compare (e.g. h200b, h200b-tp2)")
    r.add_argument("--tp", type=int, default=1)
    r.add_argument("--replicas", type=int, default=1,
                   help="data-parallel replicas of the fleet (fixed placements only)")
    r.add_argument("--replica", type=int, default=0, help="the replica this run plays")
    r.add_argument("--kv", type=int, required=True,
                   help="KV pool tokens (max_total_tokens), the same for every policy compared")
    r.add_argument("--server-arg", action="append", default=[],
                   help="extra ServerArgs as key=value (repeatable)")
    r.add_argument("--dry-run", action="store_true", help="print the settings, start nothing")
    c = sub.add_parser("compare", help="simulate replayed steps and compare")
    c.add_argument("study")
    c.add_argument("runs", nargs="+", help="runs.jsonl files")
    args = ap.parse_args()
    if args.cmd == "run":
        run(args)
    else:
        st = lengths.load(args.study)
        compare(st, [json.loads(x) for p in args.runs for x in Path(p).read_text().splitlines()
                     if x])


if __name__ == "__main__":
    main()

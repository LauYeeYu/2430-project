"""Plan one rollout step of a live RL run: which engine runs each prompt group, and what each of
its requests tells that engine (``protocol``).

The plan is made by the simulator's own functions (``fleet.label_plan``, ``fleet.replica_rows``,
``shadow.group_floor``, ``perf.replay_run.priorities``), as ``perf.replay_run.plan`` and
``step_requests`` make it for the offline replay, so a live step runs the design that was
simulated. Labels (``check_label``):

- ``default/...`` with ``clip=stock`` and ``keep=0``: SGLang's default as Miles runs it, the
  Baseline. There is no plan; the rollout runs unchanged;
- ``fleet/split=dataset/cap=<n>/unranked=1/...`` with ``rank`` 0 or 1, ``gate`` shadow or sglang,
  ``clip`` emean or stock and ``keep`` 0 or 1: our design on every engine (Ours,
  ``fleet/split=dataset/cap=512/rank=1/unranked=1/gate=shadow/clip=emean/keep=1``, and the
  ablations of ``data/settings_moonlight_e5_mem/run.sh``). The cap must hold in every step
  (``unranked=1``), since it is an engine launch setting (``--max-running-requests``).

Where a live step differs from the simulated one:

- dataset order is Miles' batch order, the order its data source hands out the groups (a shuffle
  of the dataset per epoch); the simulator and the replay use the trace's order, prompts sorted by
  key (sha1 of the text). It sets the engines' blocks and breaks ties in the ranking (every prompt
  ties at 0 in epoch 1);
- Design 3's floor uses each engine's own KV pool and the batch's mean prompt length (tokens per
  request), as the simulator does (``study_replicas``); the replay uses 100 tokens, the length of
  its stand-in prompts. Either way the floor is 64 on the Moonlight run's pools of 656k tokens.
"""

from dataclasses import dataclass

import numpy as np

from rollout_sched.fleet import label_plan, replica_rows
from rollout_sched.live.history import LiveHistory
from rollout_sched.live.protocol import FLOOR, PRIORITY, RESERVE, STEP, STEP_N
from rollout_sched.perf.replay_run import priorities
from rollout_sched.sim import EngineConfig
from rollout_sched.study_replicas import parse
from rollout_sched.study_settings import STOCK_CLIP

# the settings of a fleet label a live run implements; cap and floor are checked apart
SUPPORTED = {"split": ("dataset",), "unranked": ("1",), "rank": ("0", "1"),
             "gate": ("shadow", "sglang"), "clip": ("emean", "stock"), "keep": ("0", "1"),
             "score": ("max_all",), "light": ("0",), "lights": ("1",), "queue": ("0",),
             "graphs": ("all",), "evict": ("1",)}
TOP_LOGGED = 8  # top-ranked prompts a step's summary lists: one floor of 64 requests in groups of 8


def check_label(label: str) -> dict | None:
    """The parsed label (``study_replicas.parse``) if a live run supports it, or None for the
    Baseline (SGLang's default with stock settings). Raises ValueError for any other label, so a
    run fails at its start, not at its first step."""
    c = parse(label)
    if c["kind"] == "default":
        if (c["clip"], c["keep"], c["evict"]) != ("stock", "0", "1"):
            raise ValueError(f"{label}: SGLang's default runs live only with clip=stock/keep=0")
        return None
    bad = {k: c[k] for k, ok in SUPPORTED.items() if c[k] not in ok}
    if not c["cap"].isdigit():
        bad["cap"] = c["cap"]
    if c["floor"] != "auto" and not c["floor"].isdigit():
        bad["floor"] = c["floor"]
    if bad:
        raise ValueError(f"{label}: not supported live: {bad}; supported: cap=<n>, "
                         f"floor=<n|auto>, {SUPPORTED}")
    return c


class _Scores:
    """The step's scores as ``fleet.label_plan`` reads a history, over prompt groups numbered by
    batch position, so that its dataset order (``np.unique``) is the batch order."""

    def __init__(self, scores: np.ndarray):
        self.scores = scores

    def suspicion(self, groups, step, score) -> np.ndarray:
        return self.scores[np.asarray(groups)]


@dataclass(frozen=True)
class StepPlan:
    """One step's plan; groups are indices into the batch, ``params[g][k]`` is sample k's
    ``custom_params`` (``protocol``)."""

    label: str
    step: str  # tag of the step, sent with every request (protocol.STEP)
    epoch: int
    clip: int | None  # Design 4's reservation per new request (None: SGLang's stock clip)
    floor: list[int] | None  # Design 3's batch floor per engine (None: SGLang's admission)
    cap: int | None  # running requests per engine (--max-running-requests; None: no cap)
    keys: list[str]  # per group, its prompt key
    scores: list[float]  # per group, its ranking score (LiveHistory.suspicion)
    engine: list[int]  # per group, the engine that runs it
    params: list[list[dict]]
    requests: list[int]  # per engine, its requests in the step (protocol.STEP_N)
    # per engine, the groups whose prompts it prefills first, in admission order (keep=1): one
    # request each with max_new_tokens=0 and custom_params {PRIORITY: protocol.PROMPT_PRIORITY}
    prefill: list[list[int]]
    # groups in the order to submit them: each engine's highest-priority group first, engines
    # interleaved, so that a client-side limit on requests in flight lets the top groups through
    submit_order: list[int]

    def summary(self) -> dict:
        """A JSON-safe record of the plan for the run's per-step log."""
        top = sorted(range(len(self.keys)), key=lambda g: -self.scores[g])[:TOP_LOGGED]
        return {"label": self.label, "step": self.step, "epoch": self.epoch, "clip": self.clip,
                "floor": self.floor, "cap": self.cap,
                "groups": [self.engine.count(e) for e in range(len(self.requests))],
                "requests": self.requests, "ranked": sum(s > 0 for s in self.scores),
                "top": [{"key": self.keys[g], "score": self.scores[g], "engine": self.engine[g]}
                        for g in top if self.scores[g] > 0]}


def plan_step(label: str, history: LiveHistory, keys: list[str], samples_per_group: list[int],
              n_engines: int, kv_tokens: list[int], max_new_tokens: int, prompt_lens: list[int],
              step_tag: str) -> StepPlan | None:
    """Plan the step whose batch has prompt ``keys`` (per group, in batch order) with
    ``samples_per_group`` samples and prompts of ``prompt_lens`` tokens, on ``n_engines`` engines
    with KV pools of ``kv_tokens`` (SGLang's ``max_total_num_tokens``) and responses of at most
    ``max_new_tokens``; ``history`` holds the steps before it. None for the Baseline: the rollout
    runs stock. Mirrors ``perf.replay_run.plan`` and ``step_requests`` per engine."""
    c = check_label(label)
    if c is None:
        return None
    G = len(keys)
    if not G or len(samples_per_group) != G or len(prompt_lens) != G or min(samples_per_group) < 1:
        raise ValueError(f"{G} keys, sample counts {samples_per_group}, "
                         f"{len(prompt_lens)} prompt lengths")
    if n_engines < 1 or len(kv_tokens) != n_engines:
        raise ValueError(f"{len(kv_tokens)} KV pools for {n_engines} engines")
    epoch = history.epoch_of(keys)
    clip = history.clip(epoch) if c["clip"] == "emean" else None
    scores = history.suspicion(keys, score=c["score"])
    group = np.repeat(np.arange(G), samples_per_group)  # per request, its batch position
    sample = np.arange(len(group)) - np.repeat(np.cumsum(samples_per_group) - samples_per_group,
                                               samples_per_group)
    prompt = float(np.repeat(prompt_lens, samples_per_group).mean())
    plans = [label_plan(c, _Scores(scores), group, history.n_steps,
                        EngineConfig(kv_tokens=int(kv), max_new_tokens=max_new_tokens,
                                     clip_new_tokens=STOCK_CLIP if clip is None else clip),
                        prompt) for kv in kv_tokens]
    order, cap = plans[0][0], plans[0][1]
    floor = [int(p[3]) for p in plans] if c["gate"] == "shadow" else None
    engine, pos = [0] * G, [0] * G
    params = [[{} for _ in range(n)] for n in samples_per_group]
    requests, prefill = [], []
    for e in range(n_engines):
        rows = replica_rows(group, "fleet", n_engines, e, order, c["split"])
        prio = priorities(np.arange(len(rows)))  # sent in admission order: n, ..., 1
        for r, pr in zip(rows, prio, strict=True):
            p = {PRIORITY: int(pr), STEP: step_tag, STEP_N: len(rows)}
            if floor is not None:
                p[FLOOR] = floor[e]
            if clip is not None:
                p[RESERVE] = clip
            params[group[r]][sample[r]] = p
        sent = list(dict.fromkeys(int(g) for g in group[rows]))
        for i, g in enumerate(sent):
            engine[g], pos[g] = e, i
        first = {}  # a prompt repeated in the batch is prefilled once
        for g in sent:
            first.setdefault(keys[g], g)
        requests.append(len(rows))
        prefill.append(list(first.values()) if c["keep"] == "1" else [])
    return StepPlan(label=label, step=step_tag, epoch=epoch, clip=clip, floor=floor, cap=cap,
                    keys=[str(k) for k in keys], scores=[float(s) for s in scores],
                    engine=engine, params=params, requests=requests, prefill=prefill,
                    submit_order=sorted(range(G), key=lambda g: (pos[g], engine[g])))

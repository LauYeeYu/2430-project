"""Our one-engine design on each of several data-parallel engines, and which engine runs a prompt.

``Fleet`` binds whole prompt groups to replicas, since a prompt's samples share its KV prefix,
and each replica runs Designs 1-3 (``shadow.Shadow``) on the groups bound to it. Designs 4 and 5
and the cap are engine settings, the same on every replica. Splits:

- ``dataset``: contiguous blocks of groups in dataset order, as RL frameworks split a rollout
  batch over their engines (``sched.StaticSplit``), all bound at the start;
- ``deal``: groups dealt round-robin in rank order. With ``light=k``, the k top-ranked groups
  run alone on replica 0, the light replica, and the rest are dealt over the others (our
  design across replicas, with k and the cap replayed per epoch). With ``queue`` (an
  alternative that gains little), each replica is dealt only up to its cap plus one Design 3
  batch, and the rest wait unbound in rank order: a replica takes the next whole groups
  whenever its unfinished requests fall below that level, the light replica only once its own
  groups are done. A request that has not started holds no KV, so binding it late costs
  nothing;
- ``given``: a placement computed elsewhere, e.g. ``heddle_split``.

``groups=False`` drops Design 3 on every replica: SGLang admits whatever fits, up to the cap
(``shadow.Shadow``). ``label_plan`` turns a config label of ``study_replicas`` into the order,
cap, light groups and batch floor, the same in the simulator and in ``perf.replay_run``.

Without the queue the replicas never interact, so each replica's share of a step can be
replayed on its own (``replica_rows``; ``perf.replay_run --replicas``). Running requests never
move, and a retracted request waits again on its own replica.
"""

import numpy as np

from rollout_sched.shadow import Shadow, admission_order, group_floor
from rollout_sched.sim import DONE, Replica, Rollout, Scheduler


class Fleet(Scheduler):
    name = "fleet"

    def __init__(self, group, order, n_replicas: int, cap: int | None, floor: int,
                 split: str = "deal", light: int = 0, queue: bool = False,
                 keep_rank: bool = False, assign: dict | None = None, lights: int = 1,
                 groups: bool = True):
        """``group``: each request's group; ``order``: Design 1's admission order (a group's
        samples together, groups by rank); ``cap``: requests running at once per replica
        (None: no cap); ``floor``: Design 3's batch; ``assign``: group -> replica for
        ``split="given"``; ``light``: groups per light replica; ``lights``: light replicas
        (replicas 0..lights-1, the top light*lights groups dealt over them in rank order);
        ``groups``: Design 3 on (``shadow.Shadow``)."""
        group = np.asarray(group)
        R, n = n_replicas, len(group)
        ranked = list(dict.fromkeys(int(group[r]) for r in order))
        self.members = {g: [] for g in ranked}
        for r in order:
            self.members[int(group[r])].append(int(r))
        self.R, self.floor, self.keep_rank, self.groups = R, floor, keep_rank, groups
        self.cap = n if cap is None else cap
        self.level = self.cap + floor if queue and self.cap < n else n
        bind = {}
        self.waiting = []  # unbound groups, in rank order
        self.light, self.lights = 0, 0
        if split == "dataset":
            for i, chunk in enumerate(np.array_split(np.array(sorted(ranked)), R)):
                bind.update((int(g), i) for g in chunk)
        elif split == "deal":
            self.lights = min(lights, R - 1) if light and R > 1 else 0
            if queue and self.lights > 1:
                raise ValueError("the queue supports one light replica")
            self.light = min(light * self.lights, len(ranked))
            bind.update((g, k % self.lights) for k, g in enumerate(ranked[:self.light]))
            bulk = list(range(self.lights, R))
            load = dict.fromkeys(bulk, 0)
            rest = ranked[self.light:]
            for k, g in enumerate(rest):
                b = bulk[k % len(bulk)]
                if load[b] >= self.level:
                    self.waiting = rest[k:]
                    break
                bind[g] = b
                load[b] += len(self.members[g])
        elif split == "given":
            bind.update((int(g), int(i)) for g, i in assign.items())
        else:
            raise ValueError(f"unknown split {split!r}")
        self.initial = [[int(r) for r in order if bind.get(int(group[r])) == i] for i in range(R)]
        self.seeded = False

    def seed(self, sim: Rollout) -> None:
        """Prefill each replica's bound prompts before the step, timed, as ``replay_run`` does
        on one engine; the waiting groups' prompts are computed when a replica admits them."""
        for i, rids in enumerate(self.initial):
            sim.warm_up(np.asarray(rids, dtype=np.int64), replica=i, timed=True)
        self.seeded = True

    def start(self, sim: Rollout) -> None:
        self.shadows = [Shadow(list(rids), self.cap, self.floor, self.groups, self.keep_rank)
                        for rids in self.initial]
        for s, rids in zip(self.shadows, self.initial, strict=True):
            s.start(sim)
            if self.seeded:
                s.cached = {int(sim.group[r]) for r in rids}
        self.queue = list(self.waiting)
        self.light_open = self.light > 0
        self.late = 0  # groups bound after the start

    def _unfinished(self, sim: Rollout, i: int) -> int:
        return int((sim.state[self.shadows[i].order] != DONE).sum())

    def offer(self, sim: Rollout, rep: Replica) -> list[int]:
        i = rep.idx
        if self.light_open and i == 0:
            self.light_open = bool((sim.state[self.initial[0]] != DONE).any())
        if self.queue and not (self.light_open and i == 0):
            while self.queue and self._unfinished(sim, i) < self.level:
                rids = self.members[self.queue.pop(0)]
                self.shadows[i].add(rids)
                sim.send(i, rids)
                self.late += 1
        return self.shadows[i].offer(sim, rep)

    def keep_order(self, sim: Rollout, rep: Replica) -> list[int] | None:
        return self.shadows[rep.idx].keep_order(sim, rep)

    def on_retract(self, sim: Rollout, rep: Replica, rids: list[int]) -> None:
        self.shadows[rep.idx].on_retract(sim, rep, rids)


def label_plan(c: dict, history, prompts, step: int, engine, prompt: float) -> tuple:
    """A parsed ``fleet/...`` label's (``study_replicas.parse``) admission order (Design 1:
    groups by ``score``; ``rank=0``: dataset order), cap per replica (None: no cap; a step
    without a ranking, as in epoch 1, runs uncapped unless ``unranked=1``), groups per light
    replica (none without a ranking) and Design 3's batch floor (``auto``: ``group_floor`` of
    ``engine`` with prompts of ``prompt`` tokens)."""
    susp = history.suspicion(np.unique(prompts), step, c["score"])
    ranked = bool((susp > 0).any())
    ranking = np.argsort(-susp, kind="stable") if c["rank"] == "1" else np.arange(len(susp))
    capped = c["cap"] != "all" and (ranked or c["unranked"] == "1")
    floor = group_floor(engine, prompt) if c["floor"] == "auto" else int(c["floor"])
    return (admission_order(prompts, ranking), int(c["cap"]) if capped else None,
            int(c["light"]) if ranked else 0, floor)


def replica_rows(prompts, kind: str, n_replicas: int, replica: int, order=None,
                 split: str = "dataset", light: int = 0, lights: int = 1) -> np.ndarray:
    """The requests of one replica under a fixed placement, as indices into the step, in the
    order they are sent. ``kind="default"``: ``sched.StaticSplit``'s contiguous block of groups
    in dataset order; otherwise ``Fleet``'s placement without the queue, in admission ``order``
    (a group's samples together, groups by rank)."""
    grp = np.unique(prompts, return_inverse=True)[1]
    if kind == "default":
        chunk = np.array_split(np.unique(grp), n_replicas)[replica]
        return np.flatnonzero(np.isin(grp, chunk))
    fleet = Fleet(grp, order, n_replicas, None, 1, split, light, queue=False, lights=lights)
    return np.asarray(fleet.initial[replica], dtype=np.int64)


def heddle_split(lengths: dict, env, R: int, prompt: int) -> dict:
    """Heddle's placement across replicas (arXiv 2603.28101): groups sorted by their predicted
    longest response, cut into R contiguous blocks that minimize the largest predicted replica
    time. A block's time is the one-engine lower bound of ``bound.replica_bound`` on the
    predicted lengths. ``lengths``: group -> predicted lengths of its samples. Returns
    group -> replica."""
    groups = sorted(lengths, key=lambda g: -float(np.max(lengths[g])))
    d = [np.asarray(lengths[g], dtype=float) - 1 for g in groups]
    mx = np.array([x.max() for x in d])
    cum = lambda v: np.concatenate([[0.0], np.cumsum(v)])
    W = cum([x.sum() for x in d])
    A = cum([(x * (prompt + 1) + x * (x - 1) / 2).sum() for x in d])
    P = cum([prompt - 1 + len(x) for x in d])
    G = len(groups)
    R = min(R, G)

    def cost(i, j):  # blocks [i, j) for an array of i
        w, a, p = W[j] - W[i], A[j] - A[i], P[j] - P[i]
        return np.max(env.a[:, None] * mx[i][None] + env.b[:, None] * w[None], axis=0) \
            + env.c * a + env.pi * p

    # the largest block time, then (among ties, as when one long group sets it) the sum of the
    # block times to the 8th power, which in effect minimizes the second largest, and so on
    f, q = np.full(G + 1, np.inf), np.full(G + 1, np.inf)
    f[1:] = cost(np.zeros(G, dtype=int), np.arange(1, G + 1))  # one block
    q[1:] = f[1:] ** 8
    cut = [np.zeros(G + 1, dtype=int)]
    for _ in range(1, R):
        g, h, c = np.full(G + 1, np.inf), np.full(G + 1, np.inf), np.zeros(G + 1, dtype=int)
        for j in range(2, G + 1):
            i = np.arange(1, j)
            t = cost(i, np.full(len(i), j))
            v, w = np.maximum(f[i], t), q[i] + t ** 8
            k = int(np.lexsort((w, np.round(v, 9)))[0])
            g[j], h[j], c[j] = v[k], w[k], i[k]
        f, q = g, h
        cut.append(c)
    out, j = {}, G
    for r in range(R - 1, -1, -1):
        i = int(cut[r][j]) if r else 0
        out.update((groups[k], r) for k in range(i, j))
        j = i
    return out

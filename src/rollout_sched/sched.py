"""Rollout schedulers for the simulator (``sim.Rollout``).

A scheduler decides, every time a replica finishes a step, which waiting
requests the replica should admit (``offer``, in priority order) and which of
its running requests to move elsewhere (``preempt``). It never sees true
lengths: only prompts, groups, tokens generated so far and finished lengths.
"""

import numpy as np

from rollout_sched.sim import POOL, RUNNING, Replica, Rollout, Scheduler


class StaticSplit(Scheduler):
    """Default RL frameworks (verl-style): the step's prompts are split into R
    contiguous chunks in dataset order, groups intact; each engine runs its
    chunk FCFS with all requests sent at once."""

    name = "default"

    def start(self, sim: Rollout) -> None:
        groups = np.unique(sim.group)
        chunks = np.array_split(groups, len(sim.replicas))
        owner = {g: i for i, c in enumerate(chunks) for g in c}
        self.queues = [[] for _ in sim.replicas]
        for rid in range(sim.n):
            self.queues[owner[sim.group[rid]]].append(rid)

    def offer(self, sim: Rollout, rep: Replica) -> list[int]:
        q = self.queues[rep.idx] = [r for r in self.queues[rep.idx] if sim.state[r] == POOL]
        return q


class Assigned(Scheduler):
    """A fixed request -> replica assignment, each replica admitting its requests
    in the given order (longest first for the oracle)."""

    name = "assigned"

    def __init__(self, assignment: np.ndarray, priority: np.ndarray | None = None,
                 cap: int | None = None, refill: int = 1):
        self.assignment = np.asarray(assignment)
        self.priority = priority
        self.cap, self.refill = cap, refill  # admit only when >= refill slots are free

    def start(self, sim: Rollout) -> None:
        order = np.argsort(-self.priority, kind="stable") if self.priority is not None \
            else np.arange(sim.n)
        self.queues = [[int(r) for r in order if self.assignment[r] == i] for i in
                       range(len(sim.replicas))]

    def offer(self, sim: Rollout, rep: Replica) -> list[int]:
        q = self.queues[rep.idx] = [r for r in self.queues[rep.idx] if sim.state[r] == POOL]
        if self.cap is not None:
            free = self.cap - len(rep.running)
            return q[:free] if free >= min(self.refill, len(q)) else []
        return q


class Planner(Scheduler):
    """Online list scheduling on predicted remaining lengths (Heddle-style).
    On the first length trace it did not beat the default split; see
    docs/length_study.md for why.

    - **Priority:** requests in the pool go longest-predicted-remaining first.
    - **Placement:** each goes to the replica whose predicted finish time is the
      smallest after adding it (LPT list scheduling), where a replica's finish
      time is the bound's per-replica cost of its remaining work,
      ``max_j (a_j M + b_j W) + c A + prefill``, with M the longest predicted
      remaining length on it and W their sum. Long requests therefore spread
      out, and short ones fill the replicas that will finish first.
    - **Late binding:** a replica admits at most ``cap`` running requests; the
      rest stay in the pool and are placed when a slot frees up, with the
      estimates of that moment (progress, finished siblings). ``cap=None``
      dispatches everything at once (a static plan when ``progress`` and
      ``sibling`` are off).
    - **Migration** (``migrate``): when the replica that finishes last could
      hand a running request to another replica and both would then finish
      earlier than it does now, by more than the recompute cost, the request
      moves (at most ``max_moves`` times); it recomputes its KV there.
    """

    name = "online"

    def __init__(self, env, history, pool, cap: int | None = None, migrate: bool = False,
                 max_moves: int = 1, w_global: float = 0.1, progress: bool = True,
                 sibling: bool = True, max_len: int = 4096, name: str | None = None):
        self.env, self.history, self.pool = env, history, pool
        self.cap, self.migrate, self.max_moves = cap, migrate, max_moves
        self.est_kw = {"w_global": w_global, "progress": progress, "sibling": sibling}
        self.max_len = max_len
        if name:
            self.name = name

    def start(self, sim: Rollout) -> None:
        from rollout_sched.predict import Estimator

        self.est = Estimator(self.history, self.pool, sim.group, self.max_len, **self.est_kw)

    def on_done(self, sim: Rollout, rep: Replica, rids: list[int]) -> None:
        for r in rids:
            self.est.observe_done(r, int(sim.generated[r]))

    def _finish(self, m, w, a, p):
        e = self.env
        return np.max(e.a[:, None] * m[None] + e.b[:, None] * w[None], axis=0) + e.c * a + p

    def _loads(self, sim: Rollout):
        R = len(sim.replicas)
        m, w, a, p = (np.zeros(R) for _ in range(4))
        run = np.flatnonzero(sim.state == RUNNING)
        if len(run):
            rem = self.est.remaining(run, sim.generated[run])
            ctx = sim.prompt_len[run] + sim.generated[run]
            rep = sim.replica[run]
            np.maximum.at(m, rep, rem)
            np.add.at(w, rep, rem)
            np.add.at(a, rep, rem * (ctx + rem / 2))
        return m, w, a, p

    def offer(self, sim: Rollout, rep: Replica) -> list[int]:
        pool = np.flatnonzero(sim.state == POOL)
        if not len(pool):
            return []
        free = len(pool) if self.cap is None else self.cap - len(rep.running)
        if free <= 0:
            return []
        rem = self.est.remaining(pool, sim.generated[pool])
        order = np.argsort(-rem, kind="stable")
        m, w, a, p = self._loads(sim)
        e = self.env
        groups = [set(r.cached_groups) for r in sim.replicas]  # prompt already computed there
        mine = []
        for k in order:
            rid, r_hat = pool[k], rem[k]
            ctx = sim.prompt_len[rid] + sim.generated[rid]
            g = sim.group[rid]
            shared = sim.eng.share_prompt and sim.generated[rid] == 0
            pre = e.pi * np.array([1 if shared and g in gs else ctx for gs in groups], dtype=float)
            f = self._finish(np.maximum(m, r_hat), w + r_hat, a + r_hat * (ctx + r_hat / 2),
                             p + pre)
            r = int(np.argmin(f))
            m[r], w[r] = max(m[r], r_hat), w[r] + r_hat
            a[r] += r_hat * (ctx + r_hat / 2)
            p[r] += pre[r]
            groups[r].add(g)
            if r == rep.idx:
                mine.append(int(rid))
                if len(mine) >= free:
                    break
        return mine

    def preempt(self, sim: Rollout, rep: Replica) -> list[int]:
        if not self.migrate or len(rep.running) < 1 or len(sim.replicas) < 2:
            return []
        m, w, a, p = self._loads(sim)
        f = self._finish(m, w, a, p)
        if int(np.argmax(f)) != rep.idx:
            return []
        run = np.asarray(rep.running, dtype=np.int64)
        rem = self.est.remaining(run, sim.generated[run])
        ctx = sim.prompt_len[run] + sim.generated[run]
        area = rem * (ctx + rem / 2)
        e, moves, i = self.env, [], rep.idx
        for k in np.argsort(-rem, kind="stable"):
            rid = int(run[k])
            if sim.moves[rid] >= self.max_moves:
                continue
            keep = np.ones(len(run), bool)
            keep[k] = False
            keep[[run.tolist().index(x) for x in moves]] = False
            m_i = rem[keep].max(initial=0.0)
            f_i = self._finish(np.array([m_i]), np.array([w[i] - rem[k]]), np.array([a[i] - area[k]]),
                               np.array([p[i]]))[0]
            others = np.arange(len(f)) != i
            recompute = e.pi * ctx[k]
            f_t = self._finish(np.maximum(m, rem[k]), w + rem[k], a + area[k], p + recompute)
            f_t[~others] = np.inf
            t = int(np.argmin(f_t))
            if max(f_i, f_t[t]) + recompute < f[i]:
                moves.append(rid)
                m[i], w[i], a[i] = m_i, w[i] - rem[k], a[i] - area[k]
                m[t], w[t], a[t], p[t] = max(m[t], rem[k]), w[t] + rem[k], a[t] + area[k], \
                    p[t] + recompute
                f = self._finish(m, w, a, p)
                if int(np.argmax(f)) != i:
                    break
        return moves


class Suspect(Scheduler):
    """History-gated straggler hedging, plus stealing during the rollout.

    A replica's time is about ``a * M + b * W``: its longest request's decode
    steps at the batch-1 step time ``a``, plus every token it runs at the
    marginal token cost ``b``. The longest request (the straggler) sets the
    makespan, and every other token on its replica delays it. The schedule can
    only help if it knows where the straggler is, so both history bets are
    gated by how often history found it in recent steps (``History.hit_rate``):

    - **Isolate** (``isolate``, R >= 2): replica 0 runs only the ``k`` most
      suspicious prompts (longest response last epoch); the others are split
      evenly over the other replicas. Worth it when the straggler is in the
      suspects with probability > 1 / R, its chance on a random replica.
    - **Cap** (``cap``): a replica runs at most ``cap`` requests (the CUDA-graph
      batch limit), suspicious prompts first, admitting in batches of
      ``refill`` (a prefill step stalls every running request, so trickling
      one request at a time costs a step each). Small batches make the bulk's
      tokens cheaper for the straggler, but a straggler left out of the first
      wave starts late, so this needs the first wave to catch it.
    - **Steal** (``steal``, during the rollout): when a replica is nearly idle
      (< ``free_batch`` running, nothing queued), it takes over the request with
      the longest predicted remaining length from the replica predicted to
      finish last, if both then finish sooner, counting the recompute of the
      request's KV and ``move_cost`` seconds for the move itself; a request
      moves at most once.

    Without the bets this is the default schedule (even split, dataset order).
    """

    name = "suspect"

    def __init__(self, env, history, pool, rank: np.ndarray, k: int = 4, isolate: bool = False,
                 cap: int | None = None, refill: int = 64, steal: bool = False,
                 free_batch: int = 8, move_cost: float = 0.0, order: bool = True,
                 max_len: int = 4096, progress: bool = True, sibling: bool = True,
                 name: str | None = None):
        self.env, self.history, self.pool = env, history, pool
        self.rank = np.asarray(rank)  # group ids, most suspicious first
        self.k, self.isolate, self.cap, self.refill = k, isolate, cap, refill
        self.steal, self.free_batch, self.move_cost = steal, free_batch, move_cost
        self.order = order
        self.max_len = max_len
        self.est_kw = {"progress": progress, "sibling": sibling}
        if name:
            self.name = name

    def start(self, sim: Rollout) -> None:
        from rollout_sched.predict import Estimator

        self.est = Estimator(self.history, self.pool, sim.group, self.max_len, **self.est_kw)
        R = len(sim.replicas)
        groups = np.unique(sim.group)
        if self.isolate and R > 1:
            iso = np.isin(groups, self.rank[: self.k])
            chunks = [groups[iso]] + np.array_split(groups[~iso], R - 1)
        else:
            chunks = np.array_split(groups, R)
        pos = np.empty(len(groups), dtype=np.int64)
        pos[self.rank] = np.arange(len(self.rank))
        self.queues = []
        for c in chunks:
            if self.order:
                c = c[np.argsort(pos[c], kind="stable")]
            self.queues.append([int(r) for g in c for r in np.flatnonzero(sim.group == g)])
        self.target = {}  # rid -> replica it was moved to

    def on_done(self, sim: Rollout, rep: Replica, rids: list[int]) -> None:
        for r in rids:
            self.est.observe_done(r, int(sim.generated[r]))

    def offer(self, sim: Rollout, rep: Replica) -> list[int]:
        moved = [r for r, t in self.target.items() if t == rep.idx and sim.state[r] == POOL]
        q = self.queues[rep.idx] = [r for r in self.queues[rep.idx] if sim.state[r] == POOL]
        if self.cap is not None:
            free = self.cap - len(rep.running) - len(moved)
            q = q[:free] if free >= min(self.refill, len(q)) else []
        return moved + q

    def _finish(self, m, w, a, p):
        e = self.env
        return np.max(e.a[:, None] * m[None] + e.b[:, None] * w[None], axis=0) + e.c * a + p

    def preempt(self, sim: Rollout, rep: Replica) -> list[int]:
        if not self.steal or len(sim.replicas) < 2 or len(rep.running) <= 1:
            return []
        pending = {t for r, t in self.target.items() if sim.state[r] == POOL}
        free = [r for r in sim.replicas if len(r.running) < self.free_batch
                and not self.queues[r.idx] and r.idx not in pending and r.idx != rep.idx]
        if not free:
            return []
        run = np.flatnonzero(sim.state == RUNNING)
        rem = self.est.remaining(run, sim.generated[run])
        ctx = sim.prompt_len[run] + sim.generated[run]
        area = rem * (ctx + rem / 2)
        R = len(sim.replicas)
        m, w, a = np.zeros(R), np.zeros(R), np.zeros(R)
        where = sim.replica[run]
        np.maximum.at(m, where, rem)
        np.add.at(w, where, rem)
        np.add.at(a, where, area)
        f = self._finish(m, w, a, np.zeros(R))
        if int(np.argmax(f)) != rep.idx:
            return []
        mine = np.flatnonzero(where == rep.idx)
        k = mine[np.argmax(rem[mine])]
        rid = int(run[k])
        if sim.moves[rid] >= 1:
            return []
        rest = mine[mine != k]
        f_src = self._finish(np.array([rem[rest].max(initial=0.0)]), np.array([w[rep.idx] - rem[k]]),
                             np.array([a[rep.idx] - area[k]]), np.zeros(1))[0]
        t = min(free, key=lambda r: f[r.idx]).idx
        f_dst = self._finish(np.array([max(m[t], rem[k])]), np.array([w[t] + rem[k]]),
                             np.array([a[t] + area[k]]),
                             np.array([self.env.pi * ctx[k] + self.move_cost]))[0]
        if max(f_src, f_dst) < f[rep.idx]:
            self.target[rid] = t
            return [rid]
        return []

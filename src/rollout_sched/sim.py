"""Discrete-event simulator of one rollout (one training step) on R engine replicas.

Each replica behaves like an SGLang engine with default settings:

- every iteration it first tries a prefill (extend) step for requests waiting to
  be admitted, else runs one decode step over all running requests; with
  ``mixed_chunk`` (``--enable-mixed-chunk``) the prefill step also carries one
  decode token of every running request;
- admission follows SGLang's memory budget: the running requests plus the new
  ones must fit in the KV pool; a running request reserves ``new_token_ratio``
  times its remaining ``max_new_tokens`` (0.7, decaying to 0.098 over 600
  decode steps), a request admitted in this prefill step all of it, each
  clipped at ``clip_new_tokens`` (``SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION``, or a clip per
  request, ``Rollout(reserve=...)``, which needs a patched SGLang); at
  most ``chunk_tokens`` new tokens per prefill step and ``max_running`` requests; once an
  admission runs out of budget, SGLang tries again only after a running request finishes or is
  retracted (its ``batch_is_full`` flag), except when nothing was running: the new prefill
  batch then becomes the running batch, without the flag, and SGLang tries again at once;
- when the next decode step does not fit in the KV pool, SGLang retracts running
  requests (fewest generated tokens first, unless the scheduler gives an order)
  until it fits, frees their KV, raises ``new_token_ratio``, and re-admits them
  later after every request already offered, recomputing their output, and their
  prompt too unless the cache still holds it (without ``evict``: always);
- the samples of one prompt share its KV prefix: the first prefill of a group on a
  replica computes the prompt once, as RL frameworks do for parallel sampling, or
  ``Rollout.warm_up`` prefills the prompts before the rollout, as SGLang's parallel
  sampling does with a prefill-only request per prompt;
- with ``evict`` (the default), the radix cache keeps every prompt and, once a
  request finishes, its tokens. Whatever no running request uses (the prompts of
  groups with nothing running, finished requests' tokens) counts as free memory for
  admission, and SGLang evicts it, least recently used first, when an allocation (a
  prefill's new tokens, a decode step's token per request, the headroom after a
  retraction) needs more than the free pool. Unstarted groups' prompts were used
  last when they were prefilled, so they go first. Every request of an evicted
  prompt admitted in the same prefill step computes the prompt again; later ones
  find it cached. Without ``evict``, a prompt stays cached for the whole rollout;
- with ``swap_gbps`` (a patch of SGLang), retraction swaps a victim's KV out to host memory
  instead of dropping it, if it fits in what is left of ``host_kv_gib``: the KV of its output
  tokens is copied out, and copied back when the engine admits it again (same queue order,
  budget, reservation and ``batch_is_full`` flag as a recomputing request; with ``swap_first``,
  ahead of every other waiting request, as vLLM resumes its swapped queue first). It then
  rejoins the decode batch without computing its output again; its prompt is shared through the
  cache as above, so only an evicted prompt is computed again (a prefill row that yields no
  token). A victim that does not fit, or that another replica admits, is recomputed as by
  SGLang. Copies block the engine: each takes its KV bytes on one GPU (``StepCost.kv_bytes`` per
  token) over ``swap_gbps``, as every GPU of a tensor-parallel engine copies its own share at
  once. The copy out delays the decode step that needed the room; the copy in is part of the
  admission's prefill step, or a step of its own if nothing in it needs computing. At or below
  ``swap_breakeven_gbps``, where copying a token's KV out and back takes at least as long as the
  fastest prefill of a token, the engine never swaps (SGLang's recompute);
- step times come from the step model (``cost.StepCost``).

The scheduler owns every request that is not running. Whenever a replica
finishes a step, the scheduler can take running requests off it (migration;
they keep their tokens and recompute their KV wherever they run next) and
offers it an ordered list of requests; the replica admits the longest prefix of
that list that its budget allows. Schedulers see what a real one would: prompt,
group, tokens generated so far and finish times, never the true lengths, which
only the engine reads (``Rollout._length``).

Runs of decode steps with an unchanged batch are simulated in one go, cut at the
next request completion and every ``check_every`` steps so that schedulers get
regular chances to act.
"""

import heapq
from dataclasses import dataclass, field

import numpy as np

from rollout_sched.bound import prefill_token_floor
from rollout_sched.cost import StepCost

POOL, RUNNING, DONE = 0, 1, 2
REFRESH_EVERY, REFRESH_REQUESTS = 32, 128  # SGLang's waiting-prefix refresh (see _match_waiting)


@dataclass(frozen=True)
class EngineConfig:
    # KV pool of Qwen3-8B on two H200 (TP 2) at SGLang's default memory fraction, which leaves
    # less as the decode CUDA-graph limit grows: 1,709,227 up to 320 (SGLang's default is 256),
    # 1,689,045 at 1,024.
    kv_tokens: int = 1_709_227
    max_running: int = 4096
    chunk_tokens: int = 8192
    max_new_tokens: int = 4096
    ratio_init: float = 0.7
    ratio_min: float = 0.098
    ratio_decay_steps: int = 600
    share_prompt: bool = True
    clip_new_tokens: int = 4096  # SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION
    mixed_chunk: bool = False  # --enable-mixed-chunk
    retract_steps: int = 20  # SGLANG_RETRACT_DECODE_STEPS: ratio headroom after a retraction
    evict: bool = True  # SGLang's radix cache evicts unused prompts and finished tokens (LRU)
    # the requests of an evicted prompt in one prefill compute it once, not once each (not
    # SGLang's behavior: the most that prefix-aware admission could save)
    share_batch: bool = False
    # --radix-eviction-policy priority, with the step's prompts above every response: the cache
    # evicts finished responses, which are never reused, before any waiting prompt
    keep_prompts: bool = False
    # with keep_prompts, a prompt whose samples are all done drops to a finished response's
    # priority (a patch of SGLang), so it goes before the prompts of waiting requests; without
    # it, prompts tie and the waiting ones, used least recently, go first
    release_prompts: bool = False
    # retraction swaps KV out to host memory: the host link's bandwidth per GPU, in GB/s (1e9 B/s;
    # None: SGLang's recompute), the host memory per GPU for swapped-out KV, in GiB (None: no
    # limit), and whether a replica re-admits its swapped-out requests before any other
    swap_gbps: float | None = None
    host_kv_gib: float | None = None
    swap_first: bool = False


DEFAULT_ENGINE = EngineConfig()
# the run's swap counters per replica (``summary``, with ``swap_gbps``)
SWAP_KEYS = ("swapped", "fallbacks", "recompute_avoided", "host_peak_bytes", "host_mean_bytes",
             "copied_bytes", "copy_time")


def swap_breakeven_gbps(cost: StepCost) -> float:
    """The host-link bandwidth per GPU (GB/s) at which copying a token's KV out and back in takes
    as long as the fastest prefill of a token (``bound.prefill_token_floor``). The engine swaps
    only above it, where the copies take less time than recomputing the tokens could."""
    return 2 * cost.kv_bytes / prefill_token_floor(cost) / 1e9


@dataclass
class Replica:
    idx: int
    running: list = field(default_factory=list)
    cached_groups: set = field(default_factory=set)  # groups whose prompt the cache holds
    seen_groups: set = field(default_factory=set)  # groups whose prompt this replica computed
    # the radix cache with ``evict``: tokens outside the running requests' own KV (cached prompts
    # and finished requests), running requests per group (they lock its prompt), cached finished
    # requests per group, the LRU clock of each prompt, and a heap of (clock, kind, key) of the
    # evictable leaves (kind 0: a group's prompt, 1: a finished request's tokens)
    tree: int = 0
    locks: dict = field(default_factory=dict)
    outputs: dict = field(default_factory=dict)
    touched: dict = field(default_factory=dict)
    lru: list = field(default_factory=list)
    evicted_prompts: int = 0
    queue: list | None = None  # SGLang's waiting queue, in order (``Rollout.warm_up``)
    qpos: int = 0  # every request of ``queue`` before this one has left the pool
    calls: int = 0  # iterations in which SGLang tried to admit (its refresh counter)
    ratio: float = 0.7
    t: float = 0.0  # when the replica starts (after a timed warm-up)
    parked: bool = False
    busy: float = 0.0
    decode_steps: int = 0
    prefill_time: float = 0.0
    prefill_steps: int = 0  # admissions' prefill steps (not ``warm_up``'s)
    last_decode: float = 0.0  # time of the last decode step, if the last step was one
    peak_batch: int = 0
    retractions: int = 0
    retracted: list = field(default_factory=list)  # retracted requests, in SGLang's queue order
    pending: tuple | None = None  # (kind, data) of the action in flight
    full: bool = False  # SGLang's batch_is_full: no admission until a running request leaves
    # host memory of swapped-out KV (``swap_gbps``): tokens held now, their peak and integral
    # over time (token-seconds) since ``host_since``; victims swapped out, victims recomputed for
    # want of room, and output tokens copied back in instead of computed again
    host_tokens: int = 0
    host_peak: int = 0
    host_area: float = 0.0
    host_since: float = 0.0
    swapped: int = 0
    fallbacks: int = 0
    recompute_avoided: int = 0
    copied_bytes: int = 0  # bytes per GPU copied out and back in
    copy_time: float = 0.0


class Scheduler:
    """Base class: one global FCFS queue, offered to whichever replica asks."""

    name = "fcfs"

    def start(self, sim: "Rollout") -> None:
        self.queue = list(range(sim.n))

    def offer(self, sim: "Rollout", rep: Replica) -> list[int]:
        return [r for r in self.queue if sim.state[r] == POOL]

    def preempt(self, sim: "Rollout", rep: Replica) -> list[int]:
        return []

    def keep_order(self, sim: "Rollout", rep: Replica) -> list[int] | None:
        """Running requests of ``rep`` from most to least worth keeping when memory
        runs out (SGLang's ``retraction_policy="priority"``); None for SGLang's
        default (most generated tokens kept)."""
        return None

    def on_retract(self, sim: "Rollout", rep: Replica, rids: list[int]) -> None:
        pass

    def on_admit(self, sim: "Rollout", rep: Replica, rids: list[int]) -> None:
        pass

    def on_done(self, sim: "Rollout", rep: Replica, rids: list[int]) -> None:
        pass


class Rollout:
    def __init__(self, cost: StepCost, n_replicas: int, group: np.ndarray, prompt_len: np.ndarray,
                 length: np.ndarray, engine: EngineConfig = DEFAULT_ENGINE, check_every: int = 32,
                 move_delay: float = 0.0, reserve: np.ndarray | None = None):
        self.cost, self.eng, self.check_every = cost, engine, check_every
        self.idle_poll = 0.005  # s; an idle replica re-asks for work this often
        self.n = len(group)
        self.group = np.asarray(group)
        self.prompt_len = np.asarray(prompt_len, dtype=np.int64)
        self._length = np.minimum(np.asarray(length, dtype=np.int64), engine.max_new_tokens)
        # the reservation clip of each request (SGLang: one value for all)
        self.clip = (np.full(self.n, engine.clip_new_tokens, dtype=np.int64) if reserve is None
                     else np.asarray(reserve, dtype=np.int64))
        self.generated = np.zeros(self.n, dtype=np.int64)
        self.state = np.full(self.n, POOL)
        self.replica = np.full(self.n, -1)
        self.t_admit = np.full(self.n, np.nan)
        self.t_first = np.full(self.n, np.nan)
        self.t_done = np.full(self.n, np.nan)
        self.moves = np.zeros(self.n, dtype=np.int64)
        self.move_delay = move_delay  # s before a moved request can start elsewhere
        self.ready_at = np.zeros(self.n)
        self.replicas = [Replica(i, ratio=engine.ratio_init) for i in range(n_replicas)]
        self.now = 0.0
        self.recomputed_tokens = 0  # tokens of retracted or moved requests computed again
        self.prompt_recomputed = 0  # prompt tokens computed again after an eviction
        self.extend_tokens = 0  # tokens of the timed prefill steps
        self.swapped_on = np.full(self.n, -1)  # replica whose host memory holds a request's KV
        self._swap = False  # whether retraction swaps (``swap_gbps`` above the break-even)
        if engine.swap_gbps is not None:
            if not engine.swap_gbps > 0:
                raise ValueError(f"swap_gbps must be positive, not {engine.swap_gbps}")
            self._swap = engine.swap_gbps > swap_breakeven_gbps(cost)
            self._kv_bytes = cost.kv_bytes
            self._host_bytes = (np.inf if engine.host_kv_gib is None
                                else engine.host_kv_gib * 2**30)
        self.evict = engine.evict and engine.share_prompt  # the radix cache, below
        self._clock = 0  # its access counter
        self._plen = dict(zip(self.group.tolist(), self.prompt_len.tolist()))  # per group
        self._left = {int(g): int(c) for g, c in zip(*np.unique(self.group, return_counts=True),
                                                   strict=True)}  # samples not done, per group
        self.trace = None  # set to a list to record (replica, start, seconds, kind, batch)

    # ---- what schedulers may read -------------------------------------------------
    def finished_length(self, rid: int) -> int | None:
        return int(self.generated[rid]) if self.state[rid] == DONE else None

    def send(self, replica: int, rids) -> None:
        """Requests sent to ``replica`` after the start (``warm_up``) join the end of its
        waiting queue."""
        rep = self.replicas[replica]
        if rep.queue is not None:
            rep.queue.extend(int(r) for r in rids)

    # ---- engine ------------------------------------------------------------------
    def _kv_used(self, rep: Replica) -> int:
        """KV tokens held by the running requests; a shared prompt is stored once."""
        r = np.asarray(rep.running, dtype=np.int64)
        if not len(r):
            return 0
        if not self.eng.share_prompt:
            return int((self.prompt_len[r] + self.generated[r]).sum())
        _, first = np.unique(self.group[r], return_index=True)
        return int(self.generated[r].sum() + self.prompt_len[r[first]].sum())

    def _reserve(self, rids, ratio: float) -> float:
        r = np.asarray(rids, dtype=np.int64)
        left = np.minimum(self.eng.max_new_tokens - self.generated[r], self.clip[r])
        return float((left * ratio).sum())

    def _admit(self, rep: Replica, offered: list[int]) -> list[int]:
        """The prefix of ``offered`` that SGLang would put into one prefill step."""
        eng = self.eng
        budget = eng.kv_tokens - self._kv_used(rep) - self._reserve(rep.running, rep.ratio)
        room = eng.max_running - len(rep.running)
        chunk = eng.chunk_tokens - (len(rep.running) if eng.mixed_chunk else 0)
        fresh, locking = set(), set()
        out = []
        for rid in offered:
            if room <= 0:
                break
            g = self.group[rid]
            ctx = int(self.prompt_len[rid] + self.generated[rid])
            new = ctx - self._prefix(rep, rid, fresh)
            need = new + min(eng.max_new_tokens - self.generated[rid], self.clip[rid])
            if self.evict and g in rep.cached_groups and not rep.locks.get(g) and g not in locking:
                need += self._plen[g]  # locking a cached prompt takes it out of the evictable
            if need >= budget:
                rep.full = bool(rep.running)  # into an empty engine, SGLang loses the flag
                break
            if self.swapped_on[rid] == rep.idx:  # its output's KV is copied back, not computed
                new -= int(self.generated[rid])
            if new > chunk and out:
                break
            out.append(rid)
            locking.add(g)
            if g not in rep.seen_groups or (eng.share_batch and g not in rep.cached_groups):
                fresh.add(g)
            budget -= need
            room -= 1
            chunk -= new
            if chunk <= 0:
                break
        return out

    def _prefix(self, rep: Replica, rid: int, fresh: set) -> int:
        """Tokens of ``rid``'s context in the cache when its prefill starts; ``fresh``: the groups
        this prefill computes for the first time on ``rep``, whose requests share the prompt.
        SGLang matches the prompt (all but its last token for a new request) against the radix
        cache only, so the requests of an evicted prompt in one prefill each compute it."""
        g = self.group[rid]
        if not self.eng.share_prompt or (g not in rep.cached_groups and g not in fresh):
            return 0
        if self.generated[rid] == 0:
            return int(self.prompt_len[rid]) - 1
        return int(self.prompt_len[rid]) if self.evict else 0

    # ---- radix cache (``evict``) -----------------------------------------------------
    def _touch(self, rep: Replica, g) -> None:
        self._clock += 1
        rep.touched[g] = self._clock

    def _push_prompt(self, rep: Replica, g) -> None:
        """Make ``g``'s prompt an eviction candidate if it is an unlocked leaf."""
        if g in rep.cached_groups and not rep.locks.get(g) and not rep.outputs.get(g):
            done = self.eng.release_prompts and not self._left[int(g)]
            heapq.heappush(rep.lru, (int(self.eng.keep_prompts and not done), rep.touched[g], 0, g))

    def _unlock(self, rep: Replica, rids) -> None:
        if not self.evict:
            return
        for rid in rids:
            g = self.group[rid]
            rep.locks[g] -= 1
            self._push_prompt(rep, g)

    def _make_room(self, rep: Replica, need: int) -> None:
        """SGLang's allocation: evict least recently used leaves until ``need`` tokens are free
        (with ``keep_prompts``, every finished response before any prompt)."""
        if not self.evict:
            return
        free = self.eng.kv_tokens - rep.tree - int(self.generated[rep.running].sum())
        while free < need and rep.lru:
            _, clock, kind, key = heapq.heappop(rep.lru)
            if kind:  # a finished request's tokens
                size = int(self.generated[key])
                g = self.group[key]
                rep.outputs[g] -= 1
                self._push_prompt(rep, g)
            else:
                if (key not in rep.cached_groups or rep.locks.get(key) or rep.outputs.get(key)
                        or rep.touched[key] != clock):
                    continue  # no longer an unlocked leaf, or used since
                size = self._plen[key]
                rep.cached_groups.discard(key)
                rep.evicted_prompts += 1
            rep.tree -= size
            free += size

    def _match_waiting(self, rep: Replica, offered: list[int]) -> bool:
        """SGLang's uses of waiting prompts. In every iteration in which it may admit (not
        latched, below ``max_running``, requests waiting), it matches the request at the head of
        its waiting queue against the cache, and in every ``REFRESH_EVERY``-th the first
        ``REFRESH_REQUESTS``, head last (``SGLANG_ENABLE_WAITING_PREFIX_REFRESH``). Counts this
        iteration; whether SGLang may admit."""
        if not self.evict or rep.full or len(rep.running) >= self.eng.max_running:
            return False
        k = REFRESH_REQUESTS if rep.calls % REFRESH_EVERY == 0 else 1
        head = offered[:k] if rep.queue is None else self._waiting(rep, k)
        if not head:
            return False
        groups = list(dict.fromkeys(self.group[r] for r in head))
        rep.calls += 1
        for g in reversed(groups):
            if g in rep.cached_groups:
                self._touch(rep, g)
                self._push_prompt(rep, g)
        return True

    def _waiting(self, rep: Replica, k: int) -> list[int]:
        """The first ``k`` requests of ``rep.queue`` still in the pool."""
        q, out, i = rep.queue, [], rep.qpos
        while i < len(q) and len(out) < k:
            if self.state[q[i]] == POOL:
                out.append(q[i])
            elif not out:
                rep.qpos = i + 1
            i += 1
        return out

    # ---- host memory (``swap_gbps``) -----------------------------------------------------
    def _host_add(self, rep: Replica, tokens: int) -> None:
        rep.host_area += rep.host_tokens * (self.now - rep.host_since)
        rep.host_since = self.now
        rep.host_tokens += tokens
        rep.host_peak = max(rep.host_peak, rep.host_tokens)

    def _copy(self, rep: Replica, tokens: int) -> float:
        """Seconds the engine spends copying the KV of ``tokens`` tokens either way."""
        size = tokens * self._kv_bytes
        rep.copied_bytes += size
        dt = size / (self.eng.swap_gbps * 1e9)
        rep.copy_time += dt
        return dt

    def _swap_out(self, rep: Replica, rids: list[int]) -> float:
        """Copy to host memory the output's KV of every retracted request in ``rids`` that fits
        in what is left of the budget, in retraction order (first fit: a later, smaller victim
        may fit after one that did not); the others are recomputed. The copy's seconds."""
        if not self._swap:
            return 0.0
        tokens = 0
        for rid in rids:
            own = int(self.generated[rid])
            if (rep.host_tokens + own) * self._kv_bytes <= self._host_bytes:
                self.swapped_on[rid] = rep.idx
                self._host_add(rep, own)
                rep.swapped += 1
                tokens += own
            else:
                rep.fallbacks += 1
        return self._copy(rep, tokens)

    def _swap_in(self, rep: Replica, rid: int) -> int:
        """Free ``rid``'s host copy as ``rep`` admits it; the output tokens copied back (0 if it
        has none here: its KV, if on another replica's host, is dropped)."""
        home = self.swapped_on[rid]
        if home < 0:
            return 0
        own = int(self.generated[rid])
        self.swapped_on[rid] = -1
        self._host_add(self.replicas[home], -own)
        if home != rep.idx:
            return 0
        rep.recompute_avoided += own
        return own

    def warm_up(self, order=None, replica: int = 0, timed: bool = True) -> None:
        """Put every group's prompt into ``replica``'s cache before the rollout, in the order
        their requests first appear in ``order`` (default: by index), as SGLang's parallel
        sampling does with a prefill-only request per prompt; ``order`` is then the replica's
        waiting queue (the requests are sent in that order). ``timed``: the prefill steps
        (whole prompts packed up to ``chunk_tokens``) delay the replica's start."""
        rep = self.replicas[replica]
        rids = np.arange(self.n) if order is None else np.asarray(order, dtype=np.int64)
        rep.queue = rids.tolist()
        groups = [g for g in dict.fromkeys(self.group[rids].tolist())
                  if g not in rep.cached_groups]
        chunks, cur = [], []
        for g in groups:
            rep.cached_groups.add(g)
            rep.seen_groups.add(g)
            if self.evict:
                rep.tree += self._plen[g]
                self._touch(rep, g)
                self._push_prompt(rep, g)
            if cur and sum(cur) + self._plen[g] > self.eng.chunk_tokens:
                chunks.append(cur)
                cur = []
            cur.append(self._plen[g])
        if not timed:
            return
        for c in chunks + ([cur] if cur else []):
            dt = self.cost.extend([0] * len(c), c)
            if self.trace is not None:
                self.trace.append((replica, rep.t, dt, "prefill", 0))
            rep.t += dt
            rep.busy += dt
            rep.prefill_time += dt
            self.extend_tokens += sum(c)

    def _start_prefill(self, rep: Replica, rids: list[int]) -> float:
        decoders = list(rep.running) if self.eng.mixed_chunk else []
        prefix, extend, fresh = [], [], set()
        computed, alloc, copied = [], 0, 0  # requests that yield a token, new KV, KV copied in
        for rid in rids:
            g = self.group[rid]
            ctx = int(self.prompt_len[rid] + self.generated[rid])
            cached = self._prefix(rep, rid, fresh)
            alloc += ctx - cached
            own = self._swap_in(rep, rid)  # swapped out here: its output's KV comes back
            copied += own
            if self.generated[rid] > 0:
                self.recomputed_tokens += ctx - own - cached
            elif cached == 0 and g in rep.seen_groups and self.eng.share_prompt:
                self.prompt_recomputed += int(self.prompt_len[rid])
            if ctx - own > cached:  # (a swapped-in request only to compute its evicted prompt)
                prefix.append(cached)
                extend.append(ctx - own - cached)
            if not own:
                computed.append(rid)
            if g not in rep.seen_groups or (self.eng.share_batch and g not in rep.cached_groups):
                fresh.add(g)
        if not extend:  # only swapped-in requests whose prompts are cached: no prefill step
            decoders = []
        new_groups = {self.group[rid] for rid in rids} - rep.cached_groups
        if self.evict:  # lock the prompts, allocate (evicting), and cache the new prompts
            for rid in rids:
                g = self.group[rid]
                rep.locks[g] = rep.locks.get(g, 0) + 1
                self._touch(rep, g)
            self._make_room(rep, alloc + len(decoders))
            rep.tree += sum(self._plen[g] for g in new_groups)
        rep.cached_groups |= new_groups
        rep.seen_groups |= new_groups
        self.extend_tokens += sum(extend)
        self.state[rids] = RUNNING
        self.replica[rids] = rep.idx
        new = np.isnan(self.t_admit[rids])
        self.t_admit[np.asarray(rids)[new]] = self.now
        rep.running.extend(rids)
        rep.peak_batch = max(rep.peak_batch, len(rep.running))
        if not extend:
            rep.pending = ("resume", None)
            return self._copy(rep, copied)
        if decoders:  # one decode token of every running request rides along
            d = np.asarray(decoders, dtype=np.int64)
            prefix += (self.prompt_len[d] + self.generated[d] - 1).tolist()
            extend += [1] * len(d)
        dt = self.cost.extend(prefix, extend, mixed=bool(decoders), overlap=rep.last_decode)
        rep.last_decode = 0.0
        rep.prefill_time += dt
        rep.prefill_steps += 1
        rep.pending = ("prefill", (computed, decoders))
        if copied:
            dt += self._copy(rep, copied)
        return dt

    def _retract(self, rep: Replica, sched: Scheduler) -> list[int]:
        """SGLang's retract_decode: drop running requests (always at least one, never
        the last) until the next decode step's tokens fit in the KV pool."""
        keep = sched.keep_order(self, rep)
        if keep is None:  # most generated tokens first, then shortest prompt
            keep = sorted(rep.running, key=lambda r: (self.generated[r], -self.prompt_len[r]),
                          reverse=True)
        running = set(rep.running)
        keep = [r for r in keep if r in running]
        out = []
        while len(keep) > 1 and (not out or self.eng.kv_tokens - self._kv_used(rep) < len(keep)):
            rid = keep.pop()
            out.append(rid)
            rep.running.remove(rid)
        self.state[out] = POOL
        self.replica[out] = -1
        rep.retracted.extend(out)
        rep.retractions += len(out)
        rep.qpos = 0
        rep.full = False
        self._unlock(rep, out)  # their tokens are freed, their prompts stay cached
        self._make_room(rep, len(keep) * self.eng.retract_steps)
        k = np.asarray(rep.running, dtype=np.int64)
        rep.ratio = min(1.0, float(self.generated[k].sum() + self.eng.retract_steps * len(k))
                        / (self.eng.max_new_tokens * len(k) + 1))
        sched.on_retract(self, rep, out)
        return out

    def _start_decode(self, rep: Replica) -> float:
        r = np.asarray(rep.running, dtype=np.int64)
        left = self._length[r] - self.generated[r]
        room = self.eng.kv_tokens - self._kv_used(rep)  # each decode step adds len(r) tokens
        if room < len(r):
            raise RuntimeError("KV pool too small for the next decode step of one request")
        n = int(min(left.min(), self.check_every, room // len(r)))
        self._make_room(rep, n * len(r))
        ctx = float((self.prompt_len[r] + self.generated[r]).sum())
        dt = self.cost.decode_run(len(r), ctx, n)
        rep.last_decode = float(self.cost.decode_step(len(r), ctx / len(r) + n - 1))
        rep.pending = ("decode", n)
        return dt

    def _finish_action(self, rep: Replica) -> list[int]:
        kind, data = rep.pending
        rep.pending = None
        if kind == "prefill":
            rids, decoders = data
            r = np.asarray(rids, dtype=np.int64)
            self.generated[r] += 1
            first = np.isnan(self.t_first[r])
            self.t_first[r[first]] = self.now
            if decoders:
                self.generated[np.asarray(decoders, dtype=np.int64)] += 1
                rep.decode_steps += 1
        elif kind == "decode":  # (a "resume" only copied KV back)
            r = np.asarray(rep.running, dtype=np.int64)
            self.generated[r] += data
            rep.decode_steps += data
            ratio_step = (self.eng.ratio_init - self.eng.ratio_min) / self.eng.ratio_decay_steps
            rep.ratio = max(rep.ratio - ratio_step * data, self.eng.ratio_min)
        done = [rid for rid in rep.running if self.generated[rid] >= self._length[rid]]
        if done:
            self.state[done] = DONE
            self.t_done[done] = self.now
            gone = set(done)
            rep.running = [rid for rid in rep.running if rid not in gone]
            rep.full = False
            if self.evict:  # the finished tokens go into the cache, below the prompt
                for rid in done:
                    g = self.group[rid]
                    self._left[int(g)] -= 1
                    rep.locks[g] -= 1
                    rep.outputs[g] = rep.outputs.get(g, 0) + 1
                    rep.tree += int(self.generated[rid])
                    self._touch(rep, g)
                    heapq.heappush(rep.lru, (0, self._clock, 1, rid))
        return done

    def run(self, sched: Scheduler) -> dict:
        sched.start(self)
        heap = [(r.t, i) for i, r in enumerate(self.replicas)]
        heapq.heapify(heap)
        while heap:
            self.now, i = heapq.heappop(heap)
            rep = self.replicas[i]
            if rep.pending:
                done = self._finish_action(rep)
                if done:
                    sched.on_done(self, rep, done)
            if (self.state == DONE).all():
                break
            moved = sched.preempt(self, rep)
            if moved:
                self.state[moved] = POOL
                self.replica[moved] = -1
                self.moves[moved] += 1
                self.ready_at[moved] = self.now + self.move_delay
                gone = set(moved)
                rep.running = [rid for rid in rep.running if rid not in gone]
                self._unlock(rep, moved)
                rep.qpos = 0
                for other in self.replicas:  # wake idle replicas: there is new work
                    if other.parked:
                        other.parked = False
                        heapq.heappush(heap, (self.now, other.idx))
            offered = [r for r in sched.offer(self, rep) if self.ready_at[r] <= self.now]
            if rep.retracted:  # SGLang re-queues retracted requests behind those already sent
                rep.retracted = [r for r in rep.retracted if self.state[r] == POOL]
                seen = set(offered)
                offered += [r for r in rep.retracted if r not in seen]
            if self._swap and self.eng.swap_first and offered:  # its swapped-out requests first
                home = self.swapped_on[np.asarray(offered, dtype=np.int64)] == rep.idx
                if home.any():
                    offered = ([r for r, h in zip(offered, home, strict=True) if h]
                               + [r for r, h in zip(offered, home, strict=True) if not h])
            if not rep.running:
                rep.full = False
            may_admit = self._match_waiting(rep, offered)
            admit = [] if rep.full else self._admit(rep, offered)
            if admit:
                if rep.retracted:
                    gone = set(admit)
                    rep.retracted = [r for r in rep.retracted if r not in gone]
                sched.on_admit(self, rep, admit)
                dt = self._start_prefill(rep, admit)
            elif rep.running:
                copy = 0.0
                if self.eng.kv_tokens - self._kv_used(rep) < len(rep.running):
                    copy = self._swap_out(rep, self._retract(rep, sched))
                dt = self._start_decode(rep) + copy
                if may_admit and not rep.full:  # SGLang tries again at every decode step
                    rep.calls += rep.pending[1] - 1
            elif (self.state == POOL).any():  # the scheduler holds work back: ask again soon
                heapq.heappush(heap, (self.now + self.idle_poll, i))
                continue
            else:
                rep.parked = True
                continue
            rep.busy += dt
            if self.trace is not None:
                self.trace.append((i, self.now, dt, rep.pending[0], len(rep.running)))
            heapq.heappush(heap, (self.now + dt, i))
        if not (self.state == DONE).all():
            raise RuntimeError(f"{sched.name}: {int((self.state != DONE).sum())} requests never ran")
        return self.summary()

    def summary(self) -> dict:
        """Counters of the run; per replica (lists) where it has one. With ``swap_gbps``, also
        ``SWAP_KEYS`` (all zero at or below the break-even), with host memory per GPU: its peak
        and its mean over the makespan."""
        reps = self.replicas
        end = float(np.nanmax(self.t_done))
        out = {
            "makespan": end,
            "busy": [r.busy for r in reps],
            "prefill": [r.prefill_time for r in reps],
            "prefill_steps": [r.prefill_steps for r in reps],
            "decode_steps": [r.decode_steps for r in reps],
            "peak_batch": [r.peak_batch for r in reps],
            "retractions": [r.retractions for r in reps],
            "tokens": int(self._length.sum()),
            "moves": int(self.moves.sum()),
            "recomputed_tokens": self.recomputed_tokens,
            "prompt_recomputed": self.prompt_recomputed,
            "extend_tokens": self.extend_tokens,
            "evicted_prompts": [r.evicted_prompts for r in reps],
        }
        if self.eng.swap_gbps is not None:
            kvb = self._kv_bytes
            out.update(
                swapped=[r.swapped for r in reps],
                fallbacks=[r.fallbacks for r in reps],
                recompute_avoided=[r.recompute_avoided for r in reps],
                host_peak_bytes=[r.host_peak * kvb for r in reps],
                host_mean_bytes=[(r.host_area + r.host_tokens * (end - r.host_since)) * kvb / end
                                 for r in reps],
                copied_bytes=[r.copied_bytes for r in reps],
                copy_time=[r.copy_time for r in reps])
        return out

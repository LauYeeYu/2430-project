"""SHADOW: critical-path admission control for one SGLang engine.

With the step-time model T(B, ctx), one engine's rollout time splits into

    time = N_steps * T(1)            the critical path: at least the longest response's steps
         + sum_t (T(B_t) - T(1))     every other token at its marginal cost, rising past the knee
         + N_admissions * T_prefill  each admission is a prefill step that stalls the batch
         + recompute                 requests retracted when the KV pool overflows

A token generated during the longest response's life costs only (T(B) - T(1)) / B, about
22-31 us; one generated after it costs a whole step (4-10 ms). So: start the likely-longest
request first, run everything else in its "shadow" with the batch near the GPU's knee, and
admit in a few batches that memory can hold. Three rules on SGLang's default engine:

- R1 longest first: prompt groups (8 samples together, sharing the prefix) in last epoch's
  rank (``History.suspicion``).
- R2 cap at the knee: at most ``CAP`` running. With SGLang's default CUDA graphs (decode
  batches up to 256) that is 256: a step of 257 runs eagerly and takes ~25% longer, and
  throughput regains its level at 256 only at ~360 running. The cap holds back only requests
  the ranking calls short, so a step runs uncapped without a ranking (every prompt in its first
  epoch) and while the ranking misses the long responses (``History.ranking_holds``: in fewer
  than half of the recent ranked steps, the ``cap // 8`` top prompts held all of them).
- R3 start in batches: send only a batch that SGLang admits whole in one prefill (its KV budget
  with a mirrored ``new_token_ratio``, and its chunk limit), of at least ``min(64, 1/8 of an
  empty engine's admission)`` requests; never trickle.

An optional R4 changes two engine settings (``ENGINE`` and ``GRAPHS``): reserve 256 tokens per
new request (``SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=256``; SGLang's retraction is the safety
net) and capture decode CUDA graphs up to 1,024 (``--cuda-graph-max-bs-decode 1024``). The knee
then moves to ``CAP_GRAPHS``.

The scheduler reads no true lengths of the running step: last epoch's ranking, the lengths of
finished steps, KV use, the running set, tokens generated so far and retraction events.
"""

import numpy as np

from rollout_sched.sim import POOL, EngineConfig, Replica, Rollout, Scheduler

CAP = 256  # R2: the largest decode batch SGLang runs with CUDA graphs by default
CAP_GRAPHS = 384  # R2 with R4: the knee of decode throughput with graphs up to 1,024
GROUP = 64
GROUP_FRAC = 0.125
ENGINE = {"clip_new_tokens": 256}  # R4: SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION
GRAPHS = 1024  # R4: largest CUDA-graph decode batch


def admission_order(prompts: np.ndarray, rank_groups: np.ndarray) -> np.ndarray:
    """Request indices, all samples of a prompt together, prompts in ``rank_groups`` order
    (indices into ``np.unique(prompts)``)."""
    _, inv = np.unique(prompts, return_inverse=True)
    pos = np.empty(len(rank_groups), dtype=np.int64)
    pos[rank_groups] = np.arange(len(rank_groups))
    return np.lexsort((np.arange(len(prompts)), pos[inv]))


def group_floor(engine: EngineConfig, prompt: float) -> int:
    """R3: the smallest batch worth a prefill, min(64, 1/8 of what an empty engine admits)."""
    empty = engine.kv_tokens / (prompt + min(engine.max_new_tokens, engine.clip_new_tokens))
    return max(1, int(min(GROUP, GROUP_FRAC * empty)))


class Shadow(Scheduler):
    """R2 + R3 on one engine, given the admission order (R1) and the cap (R2, or the number
    of requests for no cap). With ``keep_rank``, SGLang retracts the lowest-ranked running
    request first (``retraction_policy="priority"`` with the rank as priority) instead of the
    one with the fewest generated tokens."""

    name = "shadow"

    def __init__(self, order: np.ndarray, cap: int, floor: int, groups: bool = True,
                 keep_rank: bool = False):
        self.order = [int(r) for r in order]
        self.cap, self.floor, self.groups, self.keep_rank = cap, floor, groups, keep_rank

    def start(self, sim: Rollout) -> None:
        self.cached = set()  # prompts whose prefix SGLang's radix cache holds
        self.ratio = sim.eng.ratio_init  # mirror of SGLang's new_token_ratio
        self.prev = {}
        self.pos = {r: i for i, r in enumerate(self.order)}

    def add(self, rids) -> None:
        """Requests given to this engine after the start (``fleet.Fleet``), last in order."""
        for r in rids:
            self.pos[int(r)] = len(self.order)
            self.order.append(int(r))

    def keep_order(self, sim: Rollout, rep: Replica) -> list[int] | None:
        return sorted(rep.running, key=self.pos.__getitem__) if self.keep_rank else None

    def on_retract(self, sim: Rollout, rep: Replica, rids: list[int]) -> None:
        """SGLang resets new_token_ratio from the requests it kept."""
        k = np.asarray(rep.running, dtype=np.int64)
        eng = sim.eng
        self.ratio = min(1.0, float(sim.generated[k].sum() + eng.retract_steps * len(k))
                         / (eng.max_new_tokens * len(k) + 1))

    def _track_ratio(self, sim: Rollout, rep: Replica) -> None:
        """new_token_ratio decays by a fixed amount per decode step, seen in the streams."""
        g = {r: int(sim.generated[r]) for r in rep.running}
        steps = max((g[r] - self.prev[r] for r in g if r in self.prev), default=0)
        eng = sim.eng
        self.ratio = max(self.ratio - steps * (eng.ratio_init - eng.ratio_min)
                         / eng.ratio_decay_steps, eng.ratio_min)
        self.prev = g

    def _fit(self, sim: Rollout, rep: Replica, cand: list[int]) -> tuple[int, bool]:
        """How many of ``cand`` SGLang admits in one prefill now (its KV budget and chunk
        limit, as in ``Rollout._admit``), and whether the chunk is full."""
        eng = sim.eng
        run = np.asarray(rep.running, dtype=np.int64)
        used = 0.0
        if len(run):
            _, first = np.unique(sim.group[run], return_index=True)
            used = float(sim.generated[run].sum() + sim.prompt_len[run[first]].sum())
        left = np.minimum(eng.max_new_tokens - sim.generated[run], sim.clip[run])
        budget = eng.kv_tokens - used - float((left * self.ratio).sum())
        chunk = eng.chunk_tokens
        groups = set(self.cached)
        k = 0
        for r in cand:
            g = int(sim.group[r])
            ctx = int(sim.prompt_len[r] + sim.generated[r])
            new = ctx - (sim.prompt_len[r] - 1 if (g in groups and sim.generated[r] == 0) else 0)
            need = new + min(eng.max_new_tokens - sim.generated[r], sim.clip[r])
            if need >= budget or (new > chunk and k):
                break
            budget -= need
            chunk -= new
            groups.add(g)
            k += 1
            if chunk <= 0:
                break
        return k, chunk <= 0

    def offer(self, sim: Rollout, rep: Replica) -> list[int]:
        q = [r for r in self.order if sim.state[r] == POOL]  # retracted requests wait again
        self._track_ratio(sim, rep)
        if not q:
            return []
        n_run = len(rep.running)
        want = max(self.cap - n_run, 0 if n_run else 1)
        if want <= 0:
            return []
        cand = q[:want]
        if self.groups:
            k, full = self._fit(sim, rep, cand)
            if n_run and k < min(self.floor, len(q)) and not full:
                return []  # never trickle: wait until a whole batch fits
            cand = cand[:max(k, 0 if n_run else 1)]
        self.cached.update(int(sim.group[r]) for r in cand)
        return cand


def make_shadow(engine: EngineConfig, history, study, step: int, prompt: float = 100,
                rank: bool = True, cap: int | None = CAP, cap_unranked: bool = False,
                trust: bool = True, groups: bool = True, floor: int | None = None,
                exact: bool = False, keep_rank: bool = False, score: str = "max") -> Shadow:
    """SHADOW for ``step`` of a length study (prompts of ``prompt`` tokens). The switches turn
    rules off: ``rank=False`` keeps dataset order (R1), ``cap=None`` drops the cap,
    ``trust=False`` keeps it while the ranking misses and ``cap_unranked`` keeps it without a
    ranking (R2), ``groups=False`` refills freely (R3). ``floor`` replaces R3's smallest batch.
    ``exact`` orders requests by their true lengths, longest first (a reference that knows
    every sample; it implies ``trust=False``). ``keep_rank``: see ``Shadow``. ``score``: the
    ranking score (``History.suspicion``)."""
    s = study.step_slice(step)
    prompts = study.prompt[s]
    susp = history.suspicion(np.unique(prompts), step, score)
    if exact:
        order, ranked, trust = np.argsort(-study.length[s], kind="stable"), True, False
    else:
        if rank:
            order = admission_order(prompts, np.argsort(-susp, kind="stable"))
        else:
            order = np.arange(len(prompts))
        ranked = cap_unranked or (susp > 0).any()
    if cap is None or not ranked or (trust and not history.ranking_holds(step, cap // 8)):
        cap = len(prompts)
    return Shadow(order, cap, group_floor(engine, prompt) if floor is None else floor, groups,
                  keep_rank)

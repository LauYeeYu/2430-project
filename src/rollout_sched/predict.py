"""Length predictions a scheduler may use, from history and from what it observes.

Before step s, the scheduler knows the lengths of every earlier step (on-policy
steps run one after another). The prior for a request of prompt p is:

- the prompt's samples from its latest earlier epoch, rescaled for drift: each
  sample is divided by the mean length of the step it was generated in and
  multiplied by the mean length of the previous step (``rescale``), so a
  prompt last seen while the policy wrote long answers is not over-predicted;
- mixed, with weight ``w_global``, with all lengths of the last ``pool_steps``
  steps, which covers prompts that changed a lot or have no history (epoch 1).

During the rollout the scheduler updates each request's remaining length from
its progress: given g generated tokens, the prior is conditioned on L > g, so
a request that outlives its prompt's history falls back to the global tail.
Siblings of the same group that finished are added to the prompt's samples
(``sibling``): they are this epoch's samples of the same prompt.

For sensitivity studies, ``source="current"`` replaces the latest earlier epoch
with the prompt's samples in the step being scheduled (an oracle that knows the
prompt but not which of its samples runs long), and ``noise`` multiplies each
(prompt, epoch) by one log-normal factor; both apply to every method below.
"""

import numpy as np

from rollout_sched.lengths import LengthStudy


def expected_max(x: np.ndarray, n: int) -> float:
    """Expected largest of n draws, with replacement, from the samples x."""
    x = np.sort(np.asarray(x, dtype=float))
    m = len(x)
    i = np.arange(1, m + 1)
    return float((((i / m) ** n - ((i - 1) / m) ** n) * x).sum())


class History:
    def __init__(self, study: LengthStudy, rescale: bool = True, pool_steps: int = 8,
                 noise: float = 0.0, seed: int = 0, source: str = "last"):
        self.study = study
        self.table = study.table()  # (prompts, epochs, n)
        self.reward = None if study.reward is None else study.table(study.reward)
        n_p, n_e, _ = self.table.shape
        self.step_of = np.full((n_p, n_e), -1)
        self.step_of[study.prompt, study.epoch - 1] = study.step
        steps = study.steps
        self.step_mean = np.zeros(steps.max() + 1)
        for s in steps:
            self.step_mean[s] = study.length[study.step_slice(s)].mean()
        self.rescale, self.pool_steps = rescale, pool_steps
        self.noise = noise  # log-normal multiplicative error on each prompt's history
        self.seed = seed
        if source not in ("last", "current"):
            raise ValueError(f"unknown source {source!r}")
        self.source = source

    def _epoch(self, p: int, step: int) -> int:
        """The epoch (0-based) whose samples of prompt p the scheduler uses at ``step``: the
        latest one before it, or with ``source="current"`` the one that runs at ``step``; -1
        if there is none."""
        if self.source == "current":
            now = np.flatnonzero(self.step_of[p] == step)
            if len(now):
                return int(now[0])
        done = np.flatnonzero((self.step_of[p] >= 0) & (self.step_of[p] < step))
        return int(done[-1]) if len(done) else -1

    def prior(self, prompts: np.ndarray, step: int) -> tuple[list[np.ndarray], np.ndarray]:
        """Per request, the prompt's rescaled history samples (empty if none), and
        the global sample pool (lengths of the last ``pool_steps`` steps)."""
        out = []
        prev = step - 1 if step > 0 else None
        lo = self.study.step_slice(max(step - self.pool_steps, 0)).start
        pool = self.study.length[lo: self.study.step_slice(step).start].astype(float)
        cache = {}
        for p in prompts:
            if p not in cache:
                e = self._epoch(p, step)
                if e < 0:
                    cache[p] = np.array([], dtype=float)
                else:
                    h = self._samples(p, e)
                    if self.rescale and prev is not None and self.step_of[p, e] < step:
                        h = h * self.step_mean[prev] / self.step_mean[self.step_of[p, e]]
                    cache[p] = h
            out.append(cache[p])
        return out, pool


    def _samples(self, p: int, e: int) -> np.ndarray:
        """Prompt p's lengths in epoch e (0-based) as the scheduler sees them:
        with ``noise``, times one log-normal factor per (prompt, epoch)."""
        h = self.table[p, e].astype(float)
        if self.noise:
            h = h * np.exp(np.random.default_rng([self.seed, p, e]).normal(0.0, self.noise))
        return h

    def suspicion(self, prompts: np.ndarray, step: int, score: str = "max") -> np.ndarray:
        """Per prompt, how likely it is to produce the step's longest response (0 without
        history). Lengths are relative to the mean length of the step they ran in.

        - ``max``: its longest sample in its latest earlier epoch;
        - ``emax``: the expected longest of n samples drawn from its n samples of that epoch
          (n = samples per prompt), which also credits a second long sample;
        - ``emax_all``: the same over its samples of every earlier epoch after the first, or of
          the first when it has no other (epoch 1 is a regime of its own);
        - ``max_all``: its longest sample over the same epochs;
        - ``<score>+fail``: the score times one plus the share of its samples that failed
          (reward 0) in its latest earlier epoch, since a prompt the policy cannot solve tends
          to run long (``+failall``: the share over the epochs of ``emax_all``);
        - ``emax_fail``: ``emax_all+fail``."""
        score = "emax_all+fail" if score == "emax_fail" else score
        base, _, fail = score.partition("+")
        if base not in ("max", "emax", "emax_all", "max_all") or fail not in ("", "fail", "failall"):
            raise ValueError(f"unknown score {score!r}")
        out = np.zeros(len(prompts))
        for i, p in enumerate(prompts):
            e = self._epoch(p, step)
            if e < 0:
                continue
            done = np.flatnonzero((self.step_of[p] >= 0) & (self.step_of[p] < step))
            later = [int(x) for x in done if x > 0] or [e]
            epochs = later if base in ("emax_all", "max_all") else [e]
            x = np.concatenate([self._samples(p, k) / self.step_mean[self.step_of[p, k]]
                                for k in epochs])
            out[i] = (x.max() if base in ("max", "max_all")
                      else expected_max(x, self.table.shape[2]))
            if fail:
                r = self.reward[p, later if fail == "failall" else [e]]
                out[i] *= 1 + float((r <= 0).mean())
        return out

    def ranking_holds(self, step: int, k: int, window: int = 29, long: int = 2000) -> bool:
        """Whether the ranking has caught the long responses lately: of the last ``window``
        steps before ``step`` that had a ranking and a response of >= ``long`` tokens, at least
        half had all such responses among the ``k`` most suspicious prompts."""
        hits = misses = 0
        for s in range(max(step - window, 0), step):
            sl = self.study.step_slice(s)
            prompts, lens = self.study.prompt[sl], self.study.length[sl]
            uniq = np.unique(prompts)
            susp = self.suspicion(uniq, s)
            if lens.max() < long or not (susp > 0).any():
                continue
            top = uniq[np.argsort(-susp, kind="stable")[:k]]
            hit = bool(np.isin(prompts[lens >= long], top).all())
            hits += hit
            misses += not hit
        return hits > 0 and hits >= misses

    def hit_rate(self, step: int, k: int, window: int = 29, long: int = 2000) -> tuple:
        """Over the last ``window`` steps before ``step`` (known once they
        finished), the fraction of steps whose responses of >= ``long`` tokens
        all came from the ``k`` most suspicious prompts (hits), and the fraction
        with such a response elsewhere (misses); the rest had none."""
        hits = misses = n = 0
        for s in range(max(step - window, 0), step):
            sl = self.study.step_slice(s)
            prompts, lens = self.study.prompt[sl], self.study.length[sl]
            n += 1
            if lens.max() < long:
                continue
            uniq = np.unique(prompts)
            top = uniq[np.argsort(-self.suspicion(uniq, s), kind="stable")[:k]]
            hit = bool(np.isin(prompts[lens >= long], top).all())
            hits += hit
            misses += not hit
        return (hits / n, misses / n) if n else (0.0, 0.0)


class Estimator:
    """Remaining-length estimates for the requests of one rollout, updated online.

    Each request's prior is a sample set with weight 1 - w (its prompt's history
    plus, with ``sibling``, the lengths of siblings that finished in this
    rollout) and the global pool with weight w (all of it when the sample set is
    empty)."""

    def __init__(self, history: list[np.ndarray], pool: np.ndarray, group: np.ndarray,
                 max_len: int, w_global: float = 0.1, sibling: bool = True,
                 progress: bool = True):
        n = len(history)
        self.group = np.asarray(group)
        self.max_len = max_len
        self.w = w_global if len(pool) else 0.0
        self.sibling, self.progress = sibling, progress
        width = max((len(h) for h in history), default=0)
        n_sib = int(np.bincount(self.group).max()) if sibling else 0
        self.samples = np.full((n, width + n_sib), np.nan)
        for i, h in enumerate(history):
            self.samples[i, : len(h)] = np.minimum(h, max_len)
        self.next_col = np.array([len(h) for h in history])
        self.pool = np.sort(np.minimum(pool, max_len)) if len(pool) else np.array([max_len / 4])
        self.pool_suffix = np.r_[np.cumsum(self.pool[::-1])[::-1], 0.0]

    def observe_done(self, rid: int, length: int) -> None:
        if not self.sibling:
            return
        members = np.flatnonzero(self.group == self.group[rid])
        self.samples[members, self.next_col[members]] = min(length, self.max_len)
        self.next_col[members] += 1

    def remaining(self, rids, generated) -> np.ndarray:
        """E[L - g | L > g] under each request's prior (g = tokens generated so
        far if ``progress``, else 0)."""
        rids = np.asarray(rids, dtype=np.int64)
        g = np.asarray(generated, dtype=float) if self.progress else np.zeros(len(rids))
        s = self.samples[rids]
        valid = ~np.isnan(s)
        cnt = valid.sum(1)
        above = valid & (s > g[:, None])
        own_w = np.where(cnt > 0, (1 - self.w) / np.maximum(cnt, 1), 0.0)
        w_pool = np.where(cnt > 0, self.w, 1.0) / len(self.pool)
        k = np.searchsorted(self.pool, g, side="right")
        mass = own_w * above.sum(1) + w_pool * (len(self.pool) - k)
        total = own_w * np.where(above, s, 0.0).sum(1) + w_pool * self.pool_suffix[k]
        with np.errstate(invalid="ignore", divide="ignore"):
            rem = np.where(mass > 0, total / mass - g, (self.max_len - g) / 2)
        return np.maximum(rem, 1.0)

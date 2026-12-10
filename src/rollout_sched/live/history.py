"""The length history a live rollout keeps: what ``predict.History`` and ``study_settings.clip_for``
read from a length trace, built online from the steps that have finished.

A step is recorded once its whole batch is done (on-policy steps run one after another), so the
plan of a step sees exactly the steps before it, as the simulator's history does. Prompts are
keyed as ``miles_lengths`` keys them (sha1 of the prompt text, first 12 hex digits), and a
prompt's epoch is the trace's: how many steps it has appeared in, counting this one.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from rollout_sched.study_settings import STOCK_CLIP

FORMAT = 1  # version of to_json's layout


class LiveHistory:
    """Response lengths of every finished step, per prompt key."""

    def __init__(self):
        self.occurrences: dict[str, list[tuple[int, np.ndarray]]] = {}  # key -> [(step, lengths)]
        self.step_total: list[int] = []  # per recorded step: sum and count of its lengths
        self.step_count: list[int] = []
        self.epoch_total: Counter = Counter()  # per prompt epoch (1-based): sum and count
        self.epoch_count: Counter = Counter()
        self.steps: list[tuple[int | None, list[str], list[list[int]]]] = []  # as recorded

    @property
    def n_steps(self) -> int:
        return len(self.step_total)

    def record(self, keys: list[str], lengths: list[list[int]],
               rollout_id: int | None = None) -> None:
        """One finished step: every group of its batch, in batch order, with its samples' response
        lengths. A key that appears twice in the batch counts once, with both groups' samples, as
        ``miles_lengths`` merges them. ``rollout_id`` (Miles' training step) guards against
        recording a step twice, which would advance its prompts' epochs."""
        if len(keys) != len(lengths) or not keys:
            raise ValueError(f"{len(keys)} keys for {len(lengths)} groups")
        if rollout_id is not None and any(r == rollout_id for r, _, _ in self.steps):
            raise ValueError(f"rollout {rollout_id} is already recorded")
        merged: dict[str, list[int]] = {}
        for k, ls in zip(keys, lengths, strict=True):
            if not len(ls) or min(ls) < 0:
                raise ValueError(f"prompt {k}: lengths {ls}")
            merged.setdefault(str(k), []).extend(int(x) for x in ls)
        step = self.n_steps
        for k, ls in merged.items():
            occ = self.occurrences.setdefault(k, [])
            occ.append((step, np.asarray(ls, dtype=np.int64)))
            self.epoch_total[len(occ)] += sum(ls)
            self.epoch_count[len(occ)] += len(ls)
        self.step_total.append(sum(sum(ls) for ls in merged.values()))
        self.step_count.append(sum(len(ls) for ls in merged.values()))
        self.steps.append((rollout_id, [str(k) for k in keys],
                           [[int(x) for x in ls] for ls in lengths]))

    def epoch_of(self, keys: list[str]) -> int:
        """The epoch of a step about to run: the epoch most of its distinct prompts are in (a
        prompt's epoch = its recorded steps + 1), the earlier one on a tie. When the dataset is a
        whole number of batches, every prompt of a step shares it; a batch that straddles two
        epochs (Miles refills it from the next shuffle) or holds a prompt text that the dataset
        repeats (whose count runs ahead) gets its majority's epoch."""
        votes = Counter(len(self.occurrences.get(str(k), ())) + 1 for k in set(keys))
        return min(votes, key=lambda e: (-votes[e], e))

    def suspicion(self, keys, step: int | None = None, score: str = "max_all") -> np.ndarray:
        """``predict.History.suspicion(..., "max_all")`` from the steps recorded before step
        number ``step`` (in record order; None: all): per prompt, its longest sample relative to
        the mean length of the step it ran in, over its epochs after the first, or over the first
        when it has no other; 0 for a prompt never seen."""
        if score != "max_all":
            raise ValueError(f"the live history ranks by max_all, not {score!r}")
        limit = self.n_steps if step is None else step
        out = np.zeros(len(keys))
        for i, k in enumerate(keys):
            occ = [o for o in self.occurrences.get(str(k), ()) if o[0] < limit]
            if occ:
                out[i] = max(int(ls.max()) / self._mean(s) for s, ls in occ[1:] or occ[:1])
        return out

    def _mean(self, step: int) -> float:
        return self.step_total[step] / self.step_count[step]

    def clip(self, epoch: int) -> int:
        """``study_settings.clip_for("emean", ...)``: the reservation per new request for a step
        of ``epoch``, the mean response length of the previous epoch; in epoch 1 (or without
        that epoch), of every finished step; ``STOCK_CLIP`` before any."""
        if self.epoch_count[epoch - 1]:
            return round(self.epoch_total[epoch - 1] / self.epoch_count[epoch - 1])
        n = sum(self.step_count)
        return round(sum(self.step_total) / n) if n else STOCK_CLIP

    def to_json(self) -> dict:
        """The recorded steps, from which ``from_json`` rebuilds the rest (JSON-safe)."""
        return {"format": FORMAT,
                "steps": [{"rollout_id": r, "keys": k, "lengths": ls} for r, k, ls in self.steps]}

    @classmethod
    def from_json(cls, d: dict) -> "LiveHistory":
        if d.get("format") != FORMAT:
            raise ValueError(f"history format {d.get('format')!r}, expected {FORMAT}")
        h = cls()
        for s in d["steps"]:
            h.record(s["keys"], s["lengths"], s["rollout_id"])
        return h

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), separators=(",", ":")))

    @classmethod
    def load(cls, path: str | Path) -> "LiveHistory":
        return cls.from_json(json.loads(Path(path).read_text()))

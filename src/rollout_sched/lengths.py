"""Per-sample response lengths of an RL run, in the ``length_study`` format.

A length study is a directory with ``lengths.csv``: one row per generated
output, with columns ``prompt_id`` (stable hash of the prompt text), ``epoch``
(1-based: how many times the prompt has been seen), ``rollout_id`` (the
training step whose rollout batch it was in), ``sample`` (index within the
prompt's group), ``length`` (response tokens), ``truncated``, ``reward``, and optionally
``prompt_len`` (prompt tokens; ``miles_lengths`` writes it).

Every training step rolls out a fixed number of prompts with ``n`` samples
each; on-policy, a step's rollout must finish before the next one starts, so a
step is the unit the schedulers work on.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class LengthStudy:
    prompt_ids: np.ndarray  # (n_prompts,) prompt hash, index = prompt number
    # one entry per sample, sorted by (step, prompt, sample)
    step: np.ndarray
    epoch: np.ndarray
    prompt: np.ndarray  # prompt number
    sample: np.ndarray
    length: np.ndarray
    truncated: np.ndarray
    max_len: int  # response cap of the run
    reward: np.ndarray | None = None  # per sample, if the CSV has it
    prompt_len: np.ndarray | None = None  # prompt tokens per sample, if the CSV has them

    @property
    def steps(self) -> np.ndarray:
        return np.unique(self.step)

    @property
    def samples_per_prompt(self) -> int:
        return int(self.sample.max()) + 1

    def table(self, values: np.ndarray | None = None) -> np.ndarray:
        """Lengths (or ``values``, one per sample) as an (n_prompts, n_epochs, n) array."""
        values = self.length if values is None else values
        n_ep = int(self.epoch.max())
        out = np.zeros((len(self.prompt_ids), n_ep, self.samples_per_prompt), dtype=values.dtype)
        out[self.prompt, self.epoch - 1, self.sample] = values
        return out

    def step_slice(self, step: int) -> slice:
        lo, hi = np.searchsorted(self.step, [step, step + 1])
        return slice(int(lo), int(hi))

    def prompt_lens(self, s: slice, default: int) -> np.ndarray:
        """Prompt tokens of each sample in ``s``: the study's own, else ``default`` each."""
        if self.prompt_len is None:
            return np.full(s.stop - s.start, default, dtype=np.int64)
        return self.prompt_len[s]


def load(path: str | Path, max_len: int | None = None) -> LengthStudy:
    """Read ``<path>/lengths.csv`` (or the CSV itself)."""
    path = Path(path)
    if path.is_dir():
        path = path / "lengths.csv"
    cols = {k: [] for k in ("prompt_id", "epoch", "rollout_id", "sample", "length", "truncated")}
    rewards, plens = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            for k, v in cols.items():
                v.append(row[k])
            if row.get("reward") not in (None, ""):
                rewards.append(row["reward"])
            if row.get("prompt_len") not in (None, ""):
                plens.append(row["prompt_len"])
    ids, prompt = np.unique(np.array(cols["prompt_id"]), return_inverse=True)
    step = np.array(cols["rollout_id"], dtype=np.int64)
    sample = np.array(cols["sample"], dtype=np.int64)
    order = np.lexsort((sample, prompt, step))
    length = np.array(cols["length"], dtype=np.int64)[order]
    truncated = np.array(cols["truncated"], dtype=np.int64)[order].astype(bool)
    return LengthStudy(
        prompt_ids=ids,
        step=step[order],
        epoch=np.array(cols["epoch"], dtype=np.int64)[order],
        prompt=prompt[order],
        sample=sample[order],
        length=length,
        truncated=truncated,
        max_len=max_len or int(length.max()),
        reward=(np.array(rewards, dtype=float)[order] if len(rewards) == len(length) else None),
        prompt_len=(np.array(plens, dtype=np.int64)[order] if len(plens) == len(length) else None),
    )

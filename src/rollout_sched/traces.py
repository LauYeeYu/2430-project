"""Rollout traces: one entry per (epoch, prompt), stored as JSONL.

Each entry records the training step the prompt was rolled out in (prompts with
the same step share one rollout batch), the prompt length, and the output
length of every sample generated for that prompt in that epoch (e.g. the GRPO
group).
"""

import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class TraceEntry:
    epoch: int
    step: int
    prompt_id: str
    prompt_len: int
    output_lens: tuple[int, ...]


def write_traces(path: str | Path, entries: Iterable[TraceEntry]) -> None:
    with open(path, "w") as f:
        f.writelines(json.dumps(asdict(e)) + "\n" for e in entries)


def read_traces(path: str | Path) -> Iterator[TraceEntry]:
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            yield TraceEntry(
                epoch=int(d["epoch"]),
                step=int(d["step"]),
                prompt_id=str(d["prompt_id"]),
                prompt_len=int(d["prompt_len"]),
                output_lens=tuple(int(x) for x in d["output_lens"]),
            )

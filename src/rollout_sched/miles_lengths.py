"""Convert a Miles run's rollout dumps (``--save-debug-rollout-data``, one ``<rollout_id>.pt`` per training step)
into a length study (``lengths.csv``, the format of ``rollout_sched.lengths``), plus each prompt's token count.

Usage: python -m rollout_sched.miles_lengths <run>/rollout_data <out dir>
"""

import argparse
import csv
import hashlib
from pathlib import Path

import torch


def convert(src: Path, out: Path) -> int:
    files = sorted(src.glob("*.pt"), key=lambda p: int(p.stem))
    out.mkdir(parents=True, exist_ok=True)
    seen: dict[str, int] = {}  # prompt id -> epochs seen so far
    rows = 0
    with open(out / "lengths.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prompt_id", "epoch", "rollout_id", "sample", "length", "truncated", "reward", "status",
                    "prompt_len"])
        for p in files:
            d = torch.load(p, weights_only=True)
            step = int(p.stem)
            groups: dict[str, list[dict]] = {}
            for s in d["samples"]:
                pid = hashlib.sha1(s["prompt"].encode()).hexdigest()[:12]
                groups.setdefault(pid, []).append(s)
            for pid, ss in groups.items():
                seen[pid] = seen.get(pid, 0) + 1
                for k, s in enumerate(sorted(ss, key=lambda s: s["index"])):
                    plen = len(s["tokens"]) - s["response_length"]
                    w.writerow([pid, seen[pid], step, k, s["response_length"],
                                int(s["status"] == "truncated"), s["reward"], s["status"], plen])
                    rows += 1
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    print(convert(a.src, a.out), "samples ->", a.out / "lengths.csv")


if __name__ == "__main__":
    main()

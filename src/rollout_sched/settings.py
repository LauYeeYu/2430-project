"""Design 2: pick the cap (or any setting) by replaying the previous epoch.

Once an epoch has finished, every length in it is known, so the simulator can replay it under
each candidate setting, each with the predictions the scheduler had at the time. The next
epoch runs with the setting that would have been fastest. Epoch 1 has no previous epoch and
runs with a fallback. ``rolling`` instead replays the last epoch's worth of finished steps
before every step.

Run as ``python -m rollout_sched.settings <study_settings json> [--family ...]`` to print, per
KV size, the time of fixed configs and of the selections, relative to SGLang's default.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

DEFAULT = "default/clip=stock/graphs=stock"


def table(recs: list[dict]) -> tuple[np.ndarray, np.ndarray, dict]:
    """steps, their epochs, and {(kv, config): makespan per step}."""
    steps = np.array(sorted({r["step"] for r in recs}))
    idx = {s: i for i, s in enumerate(steps)}
    epochs = np.zeros(len(steps), dtype=int)
    m = defaultdict(lambda: np.full(len(steps), np.nan))
    for r in recs:
        m[(r["kv"], r["config"])][idx[r["step"]]] = r["makespan"]
        epochs[idx[r["step"]]] = r["epoch"]
    return steps, epochs, dict(m)


def choose(m: dict, kv: int, family: list[str], epochs: np.ndarray, fallback: str,
           mode: str = "epoch") -> list[str]:
    """The config each step runs with. ``epoch``: the family member with the least total time
    over the previous epoch; ``rolling``: over the last epoch's worth of finished steps. Ties go
    to the earlier member, so list the most permissive setting (no cap) first: when the replay
    cannot tell the settings apart (in epoch 1 no ranking exists, so no cap binds), it keeps
    that one. Without finished steps, ``fallback``."""
    times = np.array([m[(kv, c)] for c in family])
    per_epoch = int(np.bincount(epochs).max())
    out = []
    for i, e in enumerate(epochs):
        if mode == "epoch":
            window = np.flatnonzero(epochs == e - 1)
        else:
            window = np.arange(max(i - per_epoch, 0), i)
        out.append(family[int(np.argmin(times[:, window].sum(1)))] if len(window) else fallback)
    return out


def run_time(m: dict, kv: int, picked: list[str]) -> np.ndarray:
    return np.array([m[(kv, c)][i] for i, c in enumerate(picked)])


def summary_row(t: np.ndarray, base: np.ndarray, epochs: np.ndarray) -> list[float]:
    """Total time relative to ``base`` in each epoch, then over epochs 2-6."""
    later = epochs >= 2
    return [t[epochs == e].sum() / base[epochs == e].sum() for e in np.unique(epochs)] + \
        [t[later].sum() / base[later].sum()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records")
    ap.add_argument("--family", action="append", default=[],
                    help="name=prefix|label,label,...: candidates of one selection "
                         "(prefix: every config starting with it)")
    ap.add_argument("--fallback",
                    default="ours/cap=all/floor=auto/clip=stock/check=0/retract=length")
    ap.add_argument("--show", default="", help="comma-separated fixed configs to print")
    args = ap.parse_args()
    recs = json.loads(Path(args.records).read_text())["records"]
    _, epochs, m = table(recs)
    configs = sorted({c for _, c in m})
    for kv in sorted({k for k, _ in m}, reverse=True):
        base = m[(kv, DEFAULT)]
        print(f"\nKV {kv}: time relative to {DEFAULT}")
        print(f"{'':58s}" + "".join(f"  e{e}  " for e in np.unique(epochs)) + "  e2-6")
        for c in [DEFAULT] + [c for c in args.show.split(",") if c]:
            print(f"{c[:58]:58s}" + "".join(f"{x:6.3f} " for x in summary_row(m[(kv, c)], base,
                                                                             epochs)))
        for fam in args.family:
            name, spec = fam.split("=", 1)
            members = ([c for c in configs if c.startswith(spec)] if "," not in spec
                       and spec not in configs else spec.split(","))
            for mode in ("epoch", "rolling"):
                picked = choose(m, kv, members, epochs, args.fallback, mode)
                row = summary_row(run_time(m, kv, picked), base, epochs)
                print(f"{(name + ' ' + mode)[:58]:58s}" + "".join(f"{x:6.3f} " for x in row))
                if mode == "epoch":
                    for e in np.unique(epochs):
                        print(f"    epoch {e}: {picked[int(np.flatnonzero(epochs == e)[0])]}")
            later = epochs >= 2
            best = min(members, key=lambda c: m[(kv, c)][later].sum())
            row = summary_row(m[(kv, best)], base, epochs)
            print(f"{(name + ' best fixed in hindsight')[:58]:58s}"
                  + "".join(f"{x:6.3f} " for x in row) + f"  {best}")


if __name__ == "__main__":
    main()

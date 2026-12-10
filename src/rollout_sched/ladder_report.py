"""The design ladder of ``scripts/moonlight_ladder.sh`` as markdown tables.

Run as ``python -m rollout_sched.ladder_report <study_replicas json> <families tsv> [--out md]``.
The families file has one row per line, tab-separated: section, name, and the comma-separated
config labels of the row: the candidates of Design 2's per-epoch replay, no cap first, or one
label for a fixed setting. Each row runs, in each epoch, the candidate that would have been
fastest over the previous epoch (``settings.choose``): epoch 1, which has nothing to replay, and
ties go to the first candidate. Per KV pool and section, a table gives the total rollout time
(a step lasts as long as its slowest engine) relative to the file's first row, the baseline, over
all epochs, epoch 1 and the later epochs; and, for the configs the rows ran, the prefill steps
and retracted requests per engine and step, the largest running batch of any engine, and the cap
in each epoch ("all": none).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from rollout_sched.settings import choose, run_time, table

SECTIONS = {"ladder": "Designs added one by one",
            "loo": "Each design left out of the full design",
            "order": "Design 3 before Design 2",
            "check": "Check: the baseline written as our design with every design off"}


def read_families(path: str | Path) -> list[tuple[str, str, list[str]]]:
    """(section, name, labels) per row of a families file."""
    out = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            section, name, labels = line.split("\t")
            out.append((section, name, labels.split(",")))
    return out


class Ladder:
    """The records of one ``study_replicas`` sweep, by (KV pool, config) and step."""

    def __init__(self, recs: list[dict]):
        self.steps, self.epochs, self.m = table(recs)
        idx = {int(s): i for i, s in enumerate(self.steps)}
        n = len(self.steps)
        self.stats = {}
        for r in recs:
            st = self.stats.setdefault((r["kv"], r["config"]), {
                "prefills": np.full(n, np.nan), "retractions": np.full(n, np.nan),
                "peak": np.zeros(n, dtype=int), "cap": [None] * n})
            i = idx[r["step"]]
            st["prefills"][i] = np.mean(r["prefills"])
            st["retractions"][i] = r["retractions"] / r["replicas"]
            st["peak"][i] = max(r["peak"])
            st["cap"][i] = r["cap"]
        self.kvs = sorted({kv for kv, _ in self.m}, reverse=True)

    def missing(self, labels) -> list[str]:
        """Labels without a record at some (KV pool, step)."""
        return sorted({c for kv in self.kvs for c in labels
                       if (kv, c) not in self.m or np.isnan(self.m[(kv, c)]).any()})

    def picked(self, kv: int, labels: list[str]) -> list[str]:
        return choose(self.m, kv, labels, self.epochs, labels[0], "epoch")

    def row(self, kv: int, labels: list[str], base: np.ndarray) -> dict:
        """Relative times over all epochs, epoch 1 and later ones; counters of the picks."""
        picked = self.picked(kv, labels)
        t = run_time(self.m, kv, picked)
        rel = {}
        for key, sel in (("all", self.epochs > 0), ("first", self.epochs == 1),
                         ("later", self.epochs >= 2)):
            rel[key] = t[sel].sum() / base[sel].sum() if sel.any() else np.nan
        get = lambda k: np.array([self.stats[(kv, c)][k][i] for i, c in enumerate(picked)])
        caps = []
        for e in np.unique(self.epochs):
            got = {self.stats[(kv, c)]["cap"][i] for i, c in enumerate(picked)
                   if self.epochs[i] == e}
            caps.append("/".join(sorted("all" if x is None else str(x) for x in got)))
        return {**rel, "prefills": float(get("prefills").mean()),
                "retractions": float(get("retractions").mean()), "peak": int(get("peak").max()),
                "caps": " · ".join(caps)}


def report(recs: list[dict], families: list[tuple[str, str, list[str]]], meta: dict) -> str:
    lad = Ladder(recs)
    missing = lad.missing([c for _, _, labels in families for c in labels])
    if missing:
        raise ValueError(f"no records (at some KV pool or step) for {missing}")
    last = int(lad.epochs.max())
    later = f"epochs 2-{last}" if last > 2 else "epoch 2"
    base_name, base_labels = families[0][1], families[0][2]
    intro = (f"Simulated rollouts of `{meta.get('model', '?')}` on {meta.get('replicas', '?')} "
             f"data-parallel engines (step model `{meta.get('host', '?')}`), each running a "
             "fixed contiguous share of every step's prompts; a step lasts as long as its "
             f"slowest engine. {len(lad.steps)} steps (`{meta.get('steps', 'all')}`). Times "
             f"are totals relative to the first row, {base_name}; a row with several configs "
             "picks one per epoch by replaying the previous epoch (Design 2; epoch 1 and ties: "
             "the first, no cap). Prefills and retracted requests are per engine and step; "
             "peak is the largest running batch of any engine; cap per epoch: all = none.")
    out = ["# Design ladder", "", intro, ""]
    head = (f"| | all | epoch 1 | {later} | prefills | retracted | peak | cap per epoch |\n"
            "|---|---:|---:|---:|---:|---:|---:|---|")
    fmt = lambda x: "–" if np.isnan(x) else f"{x:.3f}"
    for kv in lad.kvs:
        base = run_time(lad.m, kv, lad.picked(kv, base_labels))
        e1 = base[lad.epochs == 1].sum()
        out += [f"## KV pool {kv:,} tokens per engine", "",
                f"{base_name}: {base.sum():.0f} s in total, {e1:.0f} s in epoch 1.", ""]
        for section in dict.fromkeys(s for s, _, _ in families):
            out += [f"### {SECTIONS.get(section, section)}", "", head]
            for s, name, labels in families:
                if s != section:
                    continue
                r = lad.row(kv, labels, base)
                out.append(f"| {name} | {fmt(r['all'])} | {fmt(r['first'])} | {fmt(r['later'])} "
                           f"| {r['prefills']:.0f} | {r['retractions']:.1f} | {r['peak']} "
                           f"| {r['caps']} |")
            out.append("")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records", help="study_replicas output")
    ap.add_argument("families", help="tab-separated section, name, labels")
    ap.add_argument("--out", help="also write the markdown here")
    args = ap.parse_args()
    d = json.loads(Path(args.records).read_text())
    text = report(d["records"], read_families(args.families), d.get("meta", {}))
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

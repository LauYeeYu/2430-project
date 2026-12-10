"""How similar a prompt's response lengths are across epochs, and how well the
history and the rollout's own progress predict the stragglers.

``python -m rollout_sched.length_stats <length_study dir>`` prints markdown
tables (used in ``docs/length_study_results.md``).
"""

import argparse

import numpy as np
from scipy.stats import spearmanr

from rollout_sched.lengths import LengthStudy, load
from rollout_sched.predict import History

LONG = 2000  # a response this long sets the makespan (>= ~8x the median)


def table(header: list[str], rows: list[list]) -> str:
    fmt = [" | ".join(str(c) for c in r) for r in [header, ["---"] * len(header), *rows]]
    return "\n".join(f"| {r} |" for r in fmt)


def epochs(st: LengthStudy) -> str:
    rows = []
    for e in range(1, st.epoch.max() + 1):
        x = st.length[st.epoch == e]
        steps = np.unique(st.step[st.epoch == e])
        mx = np.array([st.length[st.step_slice(s)].max() for s in steps])
        n_long = np.array([(st.length[st.step_slice(s)] >= LONG).sum() for s in steps])
        rows.append([e, f"{x.mean():.0f}", int(np.median(x)), int(np.percentile(x, 99)),
                     f"{100 * (x >= st.max_len).mean():.2f}", int(np.median(mx)),
                     f"{n_long.mean():.1f}", f"{(mx >= LONG).mean():.2f}"])
    return table(["epoch", "mean", "median", "p99", "% at cap", "median step max",
                  f"responses >= {LONG} per step", f"P(step has one >= {LONG})"], rows)


def similarity(st: LengthStudy) -> str:
    """Per-prompt mean and max length, epoch e vs e+1."""
    T = st.table()
    H = History(st)
    rows = []
    for e in range(1, T.shape[1]):
        a, b = T[:, e - 1], T[:, e]
        r = b.mean(1) / a.mean(1)
        # mean relative to the mean of the step the prompt ran in (removes drift within epoch)
        rel_a = a.mean(1) / H.step_mean[H.step_of[:, e - 1]]
        rel_b = b.mean(1) / H.step_mean[H.step_of[:, e]]
        rows.append([f"{e} -> {e + 1}", f"{spearmanr(a.mean(1), b.mean(1))[0]:.2f}",
                     f"{spearmanr(rel_a, rel_b)[0]:.2f}", f"{spearmanr(a.max(1), b.max(1))[0]:.2f}",
                     f"{np.median(r):.2f}", f"{np.percentile(r, 5):.2f}-{np.percentile(r, 95):.2f}",
                     f"{((r > 2 / 3) & (r < 1.5)).mean():.2f}"])
    return table(["epochs", "Spearman of mean", "same, step-relative", "Spearman of max",
                  "median ratio of mean", "5-95% ratio", "share within 1.5x"], rows)


def persistence(st: LengthStudy) -> str:
    """Does a prompt that produced a long (or capped) response produce one again?"""
    T = st.table()
    rows = []
    for e in range(1, T.shape[1]):
        a, b = T[:, e - 1], T[:, e]
        cells = [f"{e} -> {e + 1}"]
        for thr in (1000, st.max_len):
            pa, pb = (a >= thr).any(1), (b >= thr).any(1)
            cells += [f"{pb[pa].mean():.2f}", f"{pb.mean():.3f}"]
        rows.append(cells)
    return table(["epochs", "P(long again), long = >= 1000", "base rate",
                  "P(capped again)", "base rate"], rows)


def suspects(st: LengthStudy, ks=(1, 4, 16, 32)) -> str:
    """How often every >= LONG response of a step came from the k prompts whose
    previous epoch had the longest responses (step-relative)."""
    H = History(st)
    rows = []
    for e in range(2, st.epoch.max() + 1):
        steps = np.unique(st.step[st.epoch == e])
        hits = {k: 0 for k in ks}
        q = 0
        for s in steps:
            sl = st.step_slice(s)
            prompts, lens = st.prompt[sl], st.length[sl]
            if lens.max() < LONG:
                continue
            q += 1
            uniq = np.unique(prompts)
            order = uniq[np.argsort(-H.suspicion(uniq, s), kind="stable")]
            for k in ks:
                hits[k] += bool(np.isin(prompts[lens >= LONG], order[:k]).all())
        rows.append([e, f"{q / len(steps):.2f}"] + [f"{hits[k] / len(steps):.2f}" for k in ks])
    return table(["epoch", f"P(step has a >= {LONG})"] + [f"... all in top {k}" for k in ks], rows)


def progress(st: LengthStudy, ts=(256, 400, 600, 800, 1000, 1500, 2000, 3000)) -> str:
    """What a request's own progress says: P(capped | L > t) and E[L | L > t]."""
    rows = []
    for t in ts:
        cells = [t]
        for sel in (st.epoch == 1, st.epoch >= 2):
            x = st.length[sel]
            x = x[x > t]
            per_step = len(x) / len(np.unique(st.step[sel]))
            cells += [f"{per_step:.1f}", f"{(x >= st.max_len).mean():.2f}", f"{x.mean():.0f}"]
        rows.append(cells)
    return table(["t (tokens so far)", "epoch 1: alive per step", "P(capped)", "E[L]",
                  "epochs 2+: alive per step", "P(capped)", "E[L]"], rows)


def siblings(st: LengthStudy) -> str:
    """Spread among the samples of one prompt in one epoch."""
    T = st.table()
    rows = []
    for e in range(1, T.shape[1] + 1):
        x = T[:, e - 1]
        r = x.max(1) / np.median(x, 1)
        n_long = (x >= LONG).sum(1)
        rows.append([e, f"{np.median(r):.2f}", f"{np.percentile(r, 90):.2f}",
                     f"{np.percentile(r, 99):.1f}", int((n_long >= 1).sum()),
                     f"{(n_long == 1).sum() / max((n_long >= 1).sum(), 1):.2f}"])
    return table(["epoch", "max/median of the 8 samples: median", "p90", "p99",
                  f"prompts with a sample >= {LONG}", "... of which only one such sample"], rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study")
    st = load(ap.parse_args().study)
    for title, f in [("Per epoch", epochs), ("Similarity between epochs", similarity),
                     ("Persistence of long responses", persistence),
                     ("Suspects: prompts that were longest last epoch", suspects),
                     ("Progress", progress), ("Siblings", siblings)]:
        print(f"### {title}\n\n{f(st)}\n")


if __name__ == "__main__":
    main()

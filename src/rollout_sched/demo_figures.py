"""The slide-11 figures from the demo's results (``rollout_sched.demo``), as PNG files in
``<out>/figures``: rollout time per epoch, the designs added one by one, each design left out, the
designs against the KV cache size, and one rollout step's running requests over time. Needs
matplotlib; ``demo.stage_figures`` calls ``make``."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rollout_sched.demo import BASE, CAP, FRAC, LADDER, LEAVE_OUT, OURS, TALK, totals

GRAY, ORANGE = "#8c8c8c", "#f47230"
RAMP = ["#84b9f3", "#519ced", "#2370cd", "#0e3d7e"]  # one step per added design
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
STYLE = {"font.size": 13, "xtick.labelsize": 12, "ytick.labelsize": 12, "axes.spines.top": False,
         "axes.spines.right": False, "axes.edgecolor": TEXT2, "text.color": TEXT,
         "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2}


def _records(out: Path, name: str) -> list[dict] | None:
    p = out / name
    return json.loads(p.read_text())["records"] if p.exists() else None


def _grid_y(ax) -> None:
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)


def make(out: Path) -> list[str]:
    """Draws every figure whose input exists; returns the names written."""
    plt.rcParams.update(STYLE)
    fig_dir = out / "figures"
    made = []

    def save(fig, name: str) -> None:
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(fig_dir / f"{name}.png", dpi=150, facecolor="white")
        plt.close(fig)
        made.append(f"{name}.png")

    head, ladder = _records(out, "headline.json"), _records(out, "ladder.json")
    oracle = _records(out, "oracle.json")
    if head:  # 1) per epoch: our design (and given exact lengths) against the baseline at 1
        tot = totals(head + (oracle or []))
        epochs = sorted({r["epoch"] for r in head})
        rel = lambda c, e: tot[(TALK, c, e)] / tot[(TALK, BASE, e)]
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        ax.axhline(1.0, color=GRAY, lw=2, label="Baseline")
        w = 0.13 if oracle else 0.0
        ax.plot([e - w for e in epochs], [rel(OURS, e) for e in epochs], "o", color=RAMP[2], ms=8,
                ls="none", label="Our design")
        if oracle:
            ax.plot([e + w for e in epochs], [rel("exact", e) for e in epochs], "D", color=ORANGE,
                    ms=7, ls="none", label="Our design, exact lengths")
        ax.set_xticks(epochs)
        ax.set_xlim(0.5, len(epochs) + 0.5)
        ax.set_ylim(0.6, 1.05)
        ax.set_xlabel("epoch")
        ax.set_ylabel("rollout time / baseline")
        _grid_y(ax)
        ax.legend(frameon=False, fontsize=11, loc="upper right", bbox_to_anchor=(1.0, 0.93))
        save(fig, "per_epoch")

    if ladder:
        tot = totals(ladder)
        rel = lambda c, kv=TALK: tot[(kv, c, "all")] / tot[(kv, BASE, "all")]
        # 2) the designs added one by one
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        vals = [rel(c) for _, c in LADDER]
        ys = list(range(len(LADDER)))[::-1]
        ax.barh(ys, vals, 0.62, color=[GRAY] + RAMP)
        for y, v in zip(ys, vals, strict=True):
            ax.text(v + 0.01, y, f"{v:.2f}", va="center", fontsize=12)
        ax.set_yticks(ys, [n for n, _ in LADDER])
        ax.set_xlim(0, 1.12)
        ax.set_xlabel("rollout time / baseline (all 5 epochs)")
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, colors=TEXT)
        save(fig, "breakdown")
        # 3) time added when one design is left out of ours
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        vals = [(tot[(TALK, c, "all")] / tot[(TALK, OURS, "all")] - 1) * 100 for _, c in LEAVE_OUT]
        ax.bar(range(len(LEAVE_OUT)), vals, 0.6, color=RAMP[2])
        for x, v in enumerate(vals):
            ax.text(x, v + 0.5, f"+{v:.0f}%" if v >= 0.95 else ("+<1%" if v > 0.05 else "0"),
                    ha="center", va="bottom", fontsize=12)
        ax.set_xticks(range(len(LEAVE_OUT)), [n.replace(" ", "\n", 1) for n, _ in LEAVE_OUT],
                      fontsize=12)
        ax.set_ylabel("rollout time added\nwhen left out")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        _grid_y(ax)
        save(fig, "breakdown_loo")
        # 4) the designs against the KV cache size
        kvs = sorted({r["kv"] for r in ladder}, reverse=True)
        if len(kvs) > 1:
            fig, ax = plt.subplots(figsize=(6.4, 3.6))
            x = [FRAC[kv] for kv in kvs]
            ax.axhline(1.0, color=GRAY, lw=2, ls="--")
            ax.text(x[-1], 1.012, "Baseline", color=TEXT2, ha="right", va="bottom", fontsize=12)
            for (name, c), col in zip(LADDER[1:], RAMP, strict=True):
                ax.plot(x, [rel(c, kv) for kv in kvs], color=col, lw=2, marker="o", ms=5,
                        label=name)
            ax.set_xlim(max(x) + 0.01, min(x) - 0.01)
            ax.set_xticks(x, [f"{kv // 1000}k" for kv in kvs])
            ax.set_xlabel("KV cache per engine (tokens)")
            ax.set_ylabel("rollout time / baseline")
            ax.set_ylim(0.6, 1.05)
            _grid_y(ax)
            ax.legend(frameon=False, fontsize=11, loc="lower left", ncol=2)
            save(fig, "kv_ablation")

    step = out / "step.json"
    if step.exists():  # 5) one rollout step: running requests per engine over time
        d = json.loads(step.read_text())
        runs = d["runs"]
        T = max(max(t + dt for _, t, dt, _, _ in r["trace"]) for r in runs)
        fig, axes = plt.subplots(len(runs), 1, figsize=(6.4, 4.4), sharex=True)
        for ax, r in zip(axes, runs, strict=True):
            tr = np.array(r["trace"])
            for e, col in ((0, RAMP[2]), (1, RAMP[0])):
                mine = tr[tr[:, 0] == e]
                mine = mine[np.argsort(mine[:, 1])]
                ax.step(mine[:, 1], mine[:, 4], where="post", color=col, lw=1.2,
                        label=f"engine {e}")
                pre = mine[mine[:, 3] > 0]
                ax.plot(pre[:, 1], np.full(len(pre), CAP * 1.08 + 30 * e), "|", color=col, ms=6)
            ax.set_ylim(0, CAP * 1.2)
            ax.set_yticks([0, CAP // 2, CAP])
            ax.set_xlim(0, T * 1.01)
            ax.set_ylabel("running requests", fontsize=11)
            ax.set_title(f"{r['name']}: {r['rec']['makespan']:.1f} s, "
                         f"{np.mean(r['rec']['prefills']):.0f} prefill steps per engine",
                         fontsize=12, loc="left")
            _grid_y(ax)
        axes[0].legend(frameon=False, fontsize=10, loc="lower left", ncol=2)
        axes[-1].set_xlabel(f"time in rollout step {d['step']} (s); ticks: prefill steps")
        save(fig, "step")
    return made


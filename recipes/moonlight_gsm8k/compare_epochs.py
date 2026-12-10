"""Compare two epochs runs (e.g. run_epochs_pair.sh's default and reloc arms) epoch by epoch.

usage: python compare_epochs.py <run-a> <run-b> [--steps-per-epoch 29]
Prints per-epoch means of step/rollout/train time, trainer throughput, reward, response length, grad norm and the
train-vs-rollout log-prob gap, plus run-b's relocation log. Epoch 1 skips its first two steps (startup, warm-up).
Whole-step times are only comparable when both runs learned alike (similar reward and response length); otherwise
compare trainer tokens/s, or measure on identical data with replay runs (compare_replays.py).
"""
import argparse
from pathlib import Path

from metrics_io import load_metrics, mean, relocation_events

TAGS = [('perf/step_time', 'step s'), ('perf/rollout_time', 'rollout s'), ('perf/train_time', 'train s'),
        ('perf/actor_train_tok_per_s', 'train tok/s'), ('perf/update_weights_time', 'update s'),
        ('rollout/raw_reward', 'reward'), ('rollout/response_len/mean', 'resp len'),
        ('rollout/truncated_ratio', 'truncated'), ('train/grad_norm', 'grad norm'),
        ('train/train_rollout_logprob_abs_diff', 'lp diff')]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run_a', type=Path)
    ap.add_argument('run_b', type=Path)
    ap.add_argument('--steps-per-epoch', type=int, default=29)
    a = ap.parse_args()
    ma, mb = load_metrics(a.run_a), load_metrics(a.run_b)
    last = max(ma['perf/step_time'])
    n = a.steps_per_epoch
    epochs = [(e + 1, e * n + (2 if e == 0 else 0), min((e + 1) * n - 1, last)) for e in range((last + n) // n)]
    print(f'A = {a.run_a.name}\nB = {a.run_b.name}')
    for epoch, lo, hi in epochs:
        print(f'\nepoch {epoch} (steps {lo}-{hi})        {"A":>10} {"B":>10}  B vs A')
        for tag, label in TAGS:
            va = mean(v for s, v in ma.get(tag, {}).items() if lo <= s <= hi)
            vb = mean(v for s, v in mb.get(tag, {}).items() if lo <= s <= hi)
            rel = f'{100 * (vb - va) / va:+6.1f}%' if va else ''
            print(f'  {label:24s} {va:10.4g} {vb:10.4g}  {rel}')
    events = relocation_events(a.run_b)
    if events:
        print(f'\nB relocations: {len(events)}, total {sum(e["total_s"] for e in events):.1f} s, '
              f'{sum(e["moved_gib"] for e in events):.0f} GiB moved')
        for e in events[:3] + events[-3:]:
            print(f'  rollout {e["rollout_id"]:3d}: {e["swaps"]:4d} swaps, {e["moved_gib"]:5.1f} GiB, '
                  f'predicted gain {100 * e["predicted_gain"]:.2f}%, {e["total_s"]:.2f} s')


if __name__ == '__main__':
    main()

"""Compare replay runs (run_replay_set.sh) step by step and over their steady state.

usage: python compare_replays.py <baseline-run> <run>... [--from-step 2]
Every replay step trains on the same batch, so differences come from the change under test. Prints per-step actor
train time, trainer tokens/s, grad norm and the train-vs-rollout log-prob gap (step 0 must match across runs that
start from the same model: it checks that the model and data are the same), the mean from --from-step on (0-based;
step 0 includes startup and warm-up) relative to the baseline, and each run's relocation log.
"""
import argparse
from pathlib import Path

from metrics_io import load_metrics, mean, relocation_events

TAGS = [('perf/actor_train_time', 'actor s'), ('perf/actor_train_tok_per_s', 'tok/s'),
        ('train/grad_norm', 'grad norm'), ('train/train_rollout_logprob_abs_diff', 'lp diff')]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', type=Path, nargs='+')
    ap.add_argument('--from-step', type=int, default=2)
    a = ap.parse_args()
    metrics = {run: load_metrics(run) for run in a.runs}
    base = None
    for run, m in metrics.items():
        print(f'== {run.name}')
        for tag, label in TAGS:
            values = m.get(tag, {})
            print(f'  {label:10s}' + ''.join(f'{values[s]:11.4g}' for s in sorted(values)))
        steady = mean(v for s, v in m.get('perf/actor_train_time', {}).items() if s >= a.from_step)
        tps = mean(v for s, v in m.get('perf/actor_train_tok_per_s', {}).items() if s >= a.from_step)
        if base is None:
            base = (steady, tps)
        print(f'  steady state (steps >= {a.from_step}): actor {steady:.2f} s ({100 * (steady / base[0] - 1):+.1f}%), '
              f'{tps:.0f} tok/s ({100 * (tps / base[1] - 1):+.1f}%)')
        for e in relocation_events(run):
            print(f'  relocate before step {e["rollout_id"]}: {e["swaps"]} swaps, {e["moved_gib"]:.1f} GiB, '
                  f'{e["total_s"]:.2f} s')


if __name__ == '__main__':
    main()

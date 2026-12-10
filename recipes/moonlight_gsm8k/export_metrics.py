"""Export local TensorBoard scalar events into a portable CSV for loss plots."""
import argparse
import csv
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run_dir', type=Path)
    p.add_argument('--list-tags', action='store_true')
    a = p.parse_args()
    rows = {}
    for f in (a.run_dir / 'tensorboard').rglob('events.out.tfevents.*'):
        accumulator = EventAccumulator(str(f), size_guidance={'scalars': 0})
        accumulator.Reload()
        for tag in accumulator.Tags().get('scalars', []):
            for event in accumulator.Scalars(tag):
                row = {'tag': tag, 'step': event.step, 'value': event.value, 'wall_time': event.wall_time}
                key = (tag, event.step)
                if key not in rows or event.wall_time > rows[key]['wall_time']:
                    rows[key] = row
    path = a.run_dir / 'metrics.csv'
    with path.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=['tag', 'step', 'value', 'wall_time'])
        writer.writeheader()
        writer.writerows(sorted(rows.values(), key=lambda r: (r['tag'], r['step'])))
    print(f'{len(rows)} metric points exported to {path}')
    if a.list_tags:
        print('\n'.join(sorted({r['tag'] for r in rows.values()})))


if __name__ == '__main__':
    main()

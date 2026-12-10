"""Expert placement stored in an expert_reloc run's checkpoint.

usage: python reloc_placement_at.py <run-dir> <iter-dir> <out-dir>
The plugin logs every placement change (init and relocate events, each with the full physical_to_logical_map) to
<run>/expert_reloc/expert_reloc.jsonl; a checkpoint holds the last placement logged before it was written. Writes
<out>/placement.json (physical slot -> logical expert, per MoE layer; usable as --expert-reloc-init) and
<out>/logical_to_physical.json (its inverse, the map permute_hf_experts.py --experts-only needs to restore the
original numbering). Writes nothing if the run never relocated or the placement is the identity.
"""
import json
import sys
from pathlib import Path


def main():
    run, iter_dir, out = map(Path, sys.argv[1:4])
    log = run / 'expert_reloc/expert_reloc.jsonl'
    if not log.is_file():
        print(f'{run}: no expert_reloc log; checkpoint has the original layout')
        return
    saved = min(f.stat().st_mtime for f in iter_dir.iterdir())  # save start (first shard written)
    events = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    events = [e for e in events if 'physical_to_logical_map' in e and e['time'] <= saved]
    if not events:
        print('no placement change before the checkpoint')
        return
    p2l = events[-1]['physical_to_logical_map']
    if all(row == sorted(row) for row in p2l):
        print('placement at the checkpoint is the identity')
        return
    l2p = [[0] * len(row) for row in p2l]
    for layer, row in enumerate(p2l):
        for slot, expert in enumerate(row):
            l2p[layer][expert] = slot
    out.mkdir(parents=True, exist_ok=True)
    (out / 'placement.json').write_text(json.dumps({'physical_to_logical_map': p2l}))
    (out / 'logical_to_physical.json').write_text(json.dumps({'physical_to_logical_map': l2p}))
    moved = sum(s != e for row in p2l for s, e in enumerate(row))
    print(f'placement from {events[-1]["event"]} at rollout {events[-1].get("rollout_id")}: {moved} slots moved')


if __name__ == '__main__':
    main()

"""Turn one saved rollout batch into a replay input for trainer-only runs (run_base_gsm8k.sh replay mode).

A replay run skips SGLang entirely: Miles' --load-debug-rollout-data feeds the trainer saved rollout batches and
sets debug_train_only (no engines, no weight sync). This script takes one rollout dump (<run>/rollout_data/<id>.pt,
written by smoke/epochs runs and by profile runs, which save them too) and writes
  <out>/batch.pt     the samples, optionally cut to the first --prompts prompt groups (GRPO keeps a prompt's
                     n samples together) and without the routing metadata (record_routing), which training ignores
  <out>/info.json    source, prompt and sample counts, token totals (what the replay run needs to size its batch)
Every replay step then trains on this same batch, so A/B runs see identical data.
  python make_replay_data.py <rollout.pt> <out-dir> [--prompts 64] [--samples-per-prompt 8]
"""
import argparse
import json
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--prompts', type=int, help='keep the first N prompt groups (default: all)')
    ap.add_argument('--samples-per-prompt', type=int, default=8)
    a = ap.parse_args()
    data = torch.load(a.src, weights_only=False)
    samples = data['samples']
    n = a.samples_per_prompt
    if len(samples) % n:
        raise SystemExit(f'{len(samples)} samples is not a multiple of {n} per prompt')
    groups = len(samples) // n
    keep = groups if a.prompts is None else a.prompts
    if keep > groups:
        raise SystemExit(f'asked for {keep} prompts, the batch has {groups}')
    samples = samples[:keep * n]
    for s in samples:
        (s.get('metadata') or {}).pop('routed_experts', None)
    gi = [s.get('group_index') for s in samples]
    if all(g is not None for g in gi) and any(gi[i] != gi[i - i % n] for i in range(len(gi))):
        raise SystemExit('samples of one prompt are not contiguous; cannot cut by prompt groups')
    a.out.mkdir(parents=True, exist_ok=True)
    torch.save({'rollout_id': data.get('rollout_id'), 'metadata': data.get('metadata', {}), 'samples': samples},
               a.out / 'batch.pt')
    lengths = [len(s['tokens']) for s in samples]
    responses = [s.get('response_length', 0) for s in samples]
    info = {'source': str(a.src.resolve()), 'source_rollout_id': data.get('rollout_id'), 'prompts': keep,
                'samples_per_prompt': n, 'samples': len(samples), 'tokens': sum(lengths),
                'mean_response_length': round(sum(responses) / len(responses), 1)}
    (a.out / 'info.json').write_text(json.dumps(info, indent=1) + '\n')
    print(json.dumps(info))


if __name__ == '__main__':
    main()

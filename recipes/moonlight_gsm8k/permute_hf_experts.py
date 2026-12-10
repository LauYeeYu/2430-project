"""Bake an EP expert placement into a Moonlight-16B-A3B (DeepSeek-V3 layout) HF checkpoint, so SGLang serves it with the trivial placement.

SGLang's --init-expert-location remaps every token's expert ids at run time (about 5% of a rollout step for
Qwen3-30B-A3B on TP4 x EP4). Renumbering the experts in the checkpoint gives the same placement at no run-time cost:
in layer l, expert slot s gets the weights of original expert p2l[l][s], and the router's output rows are
reordered the same way (gate.weight[s] = old gate.weight[p2l[l][s]], and likewise the sigmoid router's
e_score_correction_bias), so each token still picks the same experts. Placement row i is MoE layer i + 1 (layer 0 is
dense).
Only tensor names change for expert weights; the router rows are permuted.

Usage: python permute_hf_experts.py <hf-dir> <placement.json> <out-dir> [--experts-only]
  --experts-only renames expert tensors but leaves the router rows as they are. Use it to undo a physical expert
  layout whose router already speaks logical ids (an expert_reloc checkpoint: pass its logical -> physical map,
  i.e. row[e] = the slot holding logical expert e, to get the logical HF numbering back).
  placement.json: {"physical_to_logical_map": [[...64 ids...] x 26 MoE layers]} (place_experts_ls.py)
"""
import argparse
import json
import re
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

EXPERT = re.compile(r'^(model\.layers\.(\d+)\.mlp\.experts\.)(\d+)(\..+)$')
GATE = re.compile(r'^model\.layers\.(\d+)\.mlp\.gate\.(weight|e_score_correction_bias)$')
FIRST_MOE_LAYER = 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('hf_dir', type=Path)
    ap.add_argument('placement', type=Path)
    ap.add_argument('out_dir', type=Path)
    ap.add_argument('--experts-only', action='store_true', help='do not permute router rows')
    a = ap.parse_args()
    if a.out_dir.exists():
        raise SystemExit(f'{a.out_dir} exists')
    p2l = json.loads(a.placement.read_text())['physical_to_logical_map']
    num_experts = json.loads((a.hf_dir / 'config.json').read_text())['n_routed_experts']
    for row in p2l:
        assert sorted(row) == list(range(num_experts)), 'each layer must be a permutation (no redundant experts)'
    pos = {FIRST_MOE_LAYER + i: {e: s for s, e in enumerate(row)} for i, row in enumerate(p2l)}  # HF layer -> expert -> slot

    a.out_dir.mkdir(parents=True)
    index = json.loads((a.hf_dir / 'model.safetensors.index.json').read_text())
    new_map = {}
    renamed = permuted = 0
    for shard in sorted(set(index['weight_map'].values())):
        out = {}
        with safe_open(a.hf_dir / shard, framework='pt') as f:
            for k in f.keys():  # noqa: SIM118 (safe_open handles are not iterable)
                t = f.get_tensor(k)
                if m := EXPERT.match(k):
                    k = f'{m[1]}{pos[int(m[2])][int(m[3])]}{m[4]}'
                    renamed += 1
                elif (m := GATE.match(k)) and not a.experts_only:
                    assert t.shape[0] == num_experts, t.shape
                    t = t[torch.tensor(p2l[int(m[1]) - FIRST_MOE_LAYER])].contiguous()
                    permuted += 1
                out[k] = t
                new_map[k] = shard
        save_file(out, a.out_dir / shard, metadata={'format': 'pt'})
        print(f'{shard}: {len(out)} tensors', flush=True)
    assert len(new_map) == len(index['weight_map']), 'renaming must be one-to-one'
    index['weight_map'] = new_map
    (a.out_dir / 'model.safetensors.index.json').write_text(json.dumps(index, indent=2))
    for f in a.hf_dir.iterdir():
        if f.is_file() and not f.name.endswith('.safetensors') and f.name != 'model.safetensors.index.json':
            shutil.copy(f, a.out_dir / f.name)
    print(f'renamed {renamed} expert tensors, permuted {permuted} router tensors', flush=True)
    assert permuted == (0 if a.experts_only else 2 * len(p2l)), permuted


if __name__ == '__main__':
    main()

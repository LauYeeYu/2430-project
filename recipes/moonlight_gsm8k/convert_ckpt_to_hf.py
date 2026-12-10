"""Convert a recipe Megatron torch_dist checkpoint (iter_*) to HF safetensors for standalone SGLang.

Miles' tools/convert_torch_dist_to_hf.py reads the Megatron args from <iter>/common.pt, which this recipe's
checkpoints do not contain. Miles' DeepSeek-V3 converter (the one weight sync to SGLang uses) needs only the model
shape, so this wrapper builds those args from the original HF config.json (Moonlight-16B-A3B) and otherwise runs the tool's own loader and writer (model weights only; the
optimizer state is skipped).
Usage: python convert_ckpt_to_hf.py <iter-dir> <out-dir> <origin-hf-dir>
"""
import argparse
import importlib.util
import json
import os
import shutil
import time
from pathlib import Path

import torch.distributed.checkpoint as dist_cp

TOOL = Path(os.environ.get('MILES_SRC_DIR', '/root/miles')) / 'tools/convert_torch_dist_to_hf.py'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('input_dir', type=Path)
    ap.add_argument('output_dir', type=Path)
    ap.add_argument('origin_hf_dir', type=Path)
    a = ap.parse_args()
    if a.output_dir.exists():
        raise SystemExit(f'{a.output_dir} exists')
    spec = importlib.util.spec_from_file_location('convert_tool', TOOL)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)

    cfg = json.loads((a.origin_hf_dir / 'config.json').read_text())
    assert cfg['model_type'] == 'deepseek_v3', cfg['model_type']
    # kv_channels / num_query_groups only matter for linear_qkv (absent in MLA); values as the recipe's model args.
    backend = argparse.Namespace(
        hidden_size=cfg['hidden_size'], kv_channels=128, num_attention_heads=cfg['num_attention_heads'],
        num_query_groups=cfg['num_attention_heads'], num_experts=cfg['n_routed_experts'],
        num_layers=cfg['num_hidden_layers'], vocab_size=cfg['vocab_size'], hf_checkpoint=str(a.origin_hf_dir),
        indexer_rope_interleave=False)

    state_dict = {}
    t = time.time()
    dist_cp.state_dict_loader._load_state_dict(state_dict, storage_reader=tool.WrappedStorageReader(str(a.input_dir)),
                                               planner=tool.EmptyStateDictLoadPlanner(), no_dist=True)
    print(f'loaded {len(state_dict)} tensors in {time.time() - t:.0f}s', flush=True)
    args = argparse.Namespace(backend=backend, hf_checkpoint=a.origin_hf_dir)
    tool.save_tensors(args, 'deepseekv3', state_dict, str(a.output_dir), 5 * 1024**3)
    for f in a.origin_hf_dir.iterdir():
        if f.is_file() and not f.name.startswith('model') and f.suffix != '.safetensors':
            shutil.copy(f, a.output_dir / f.name)
    # Every original HF tensor must come back with the same shape (a missing mapping would silently drop weights).
    orig = json.loads((a.origin_hf_dir / 'model.safetensors.index.json').read_text())['weight_map']
    new = json.loads((a.output_dir / 'model.safetensors.index.json').read_text())['weight_map']
    # rotary_emb.inv_freq: RoPE constants that HF recomputes (not learned), absent from Megatron checkpoints.
    missing = sorted(k for k in set(orig) - set(new) if not k.endswith('rotary_emb.inv_freq'))
    extra = sorted(set(new) - set(orig))
    print(f'tensors: original {len(orig)}, converted {len(new)}, missing {missing[:10]}, extra {extra[:10]}', flush=True)
    assert not missing and not extra
    print('done', flush=True)


if __name__ == '__main__':
    main()

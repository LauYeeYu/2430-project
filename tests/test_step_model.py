import json
from pathlib import Path

import numpy as np
import pytest

from rollout_sched.perf.model_spec import ModelSpec
from rollout_sched.perf.step_model import (
    EngineConfig,
    Step,
    StepModel,
    fa3_num_splits,
    stack_work,
    step_work,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "models"
ENG = EngineConfig(decode_capture_bs=(1, 2, 4, 8, 16, 256), prefill_capture_tokens=(4, 8, 64, 8192))


@pytest.fixture
def qwen3_8b():
    return ModelSpec.from_hf_config(CONFIGS / "Qwen3-8B")


def test_model_spec_qwen3_8b(qwen3_8b):
    # 36 layers x (qkv 4096x6144 + o 4096x4096 + gate_up 4096x24576 + down 12288x4096)
    assert qwen3_8b.layer_params * qwen3_8b.n_layers == 6_945_767_424
    assert qwen3_8b.kv_bytes_per_token == 36 * 2 * 8 * 128 * 2


def test_tp_shard(qwen3_8b):
    half = qwen3_8b.shard(2)
    assert (half.n_q_heads, half.n_kv_heads, half.intermediate) == (16, 4, 6144)
    assert half.layer_params * 2 == qwen3_8b.layer_params  # every GEMM splits evenly
    assert qwen3_8b.shard(16).n_kv_heads == 1  # fewer KV heads than ranks: replicated
    with pytest.raises(ValueError):
        qwen3_8b.shard(3)


def test_tp_work_and_fit(qwen3_8b):
    from dataclasses import replace

    tp2 = replace(ENG, tp_size=2)
    step = Step("extend", np.array([0.0]), np.array([4096.0]))
    w1, w2 = step_work(qwen3_8b, ENG, step), step_work(qwen3_8b, tp2, step)
    assert w1["comm_calls"] == 0 and w2["comm_calls"] == 2 * 36 + 2
    assert np.allclose(w2["attn_flops"] * 2, w1["attn_flops"])
    assert np.allclose(w2["gemm_flops"][2:] * 2, w1["gemm_flops"][2:])
    # all-reduces of 4096 tokens x hidden in bf16, ring factor 2 (tp - 1) / tp = 1
    assert w2["comm_bytes"] > (2 * 36 + 1) * 4096 * 4096 * 2
    with pytest.raises(ValueError):  # a TP step needs a model fitted with TP
        StepModel().predict(qwen3_8b, tp2, step)

    steps = [Step("extend", np.zeros(1), np.array([t])) for t in (64.0, 512.0, 2048.0, 8192.0)]
    steps += [Step.decode([c] * r) for c in (512, 4096) for r in (1, 8, 64, 200)]
    work = stack_work([step_work(qwen3_8b, tp2, s) for s in steps])
    truth = StepModel({**StepModel().params, "t_comm": 8e-6, "B_comm": 300e9}, tp=True)
    m = StepModel.fit(work, truth.predict_work(work))
    assert m.tp and np.allclose(m.predict_work(work), truth.predict_work(work), rtol=0.02)
    again = StepModel.from_json(m.to_json())
    assert again.tp and "t_comm" in again.to_json()["params"]


def test_dispatch_padding():
    assert ENG.dispatch("decode", 3, 3) == (True, 4)
    assert ENG.dispatch("decode", 300, 300) == (False, 300)  # beyond the largest decode graph
    assert ENG.dispatch("extend", 1, 40) == (True, 64)
    assert ENG.dispatch("extend", 1, 20) == (False, 20)  # 64 > 2 x 20: too much padding
    assert ENG.dispatch("extend", 1, 9000) == (False, 9000)


def test_fa3_num_splits():
    # Example from FlashAttention-3's heuristics.h: 48 blocks on 108 SMs -> 2 splits.
    assert fa3_num_splits(48, 108, 64) == 2
    assert fa3_num_splits(200, 132, 64) == 1  # grid already fills the GPU
    assert fa3_num_splits(8, 132, 3) == 1  # too few KV blocks to split


def test_attention_work_is_causal(qwen3_8b):
    w = step_work(qwen3_8b, ENG, Step("extend", np.array([100]), np.array([4])))
    attended = 4 * 100 + 4 * 5 / 2
    per_token = 4 * qwen3_8b.n_q_heads * qwen3_8b.head_dim * qwen3_8b.n_layers
    assert w["attn_flops"] == pytest.approx(attended * per_token)
    assert w["kv_bytes"] == 104 * qwen3_8b.kv_bytes_per_token


def test_decode_step_and_critical_path(qwen3_8b):
    w = step_work(qwen3_8b, ENG, Step.decode([10, 20]))
    assert w["kv_bytes"] == 30 * qwen3_8b.kv_bytes_per_token
    assert w["cp_tokens"] == 0  # decode batches split long rows dynamically
    mixed = Step("extend", np.array([0, 30000]), np.array([512, 1]))
    assert step_work(qwen3_8b, ENG, mixed)["cp_tokens"] == 30001 * qwen3_8b.n_layers


def test_prediction_grows_with_context(qwen3_8b):
    model = StepModel()
    work = stack_work([step_work(qwen3_8b, ENG, Step.decode([c] * 32)) for c in (512, 4096, 32768)])
    t = model.predict_work(work)
    assert np.all(np.diff(t) > 0)


def test_flashinfer_decode_splits():
    from rollout_sched.perf.step_model import flashinfer_decode_sm_tokens

    # A lone long request is split across the grid; fractional contexts must terminate.
    assert flashinfer_decode_sm_tokens(np.array([32771.5]), 0, 8, 188) < 2000
    # A full grid (64 x 8 heads >= 376 CTAs) is not split: the long request streams alone.
    straggler = np.array([32003.5] + [515.5] * 63)
    assert flashinfer_decode_sm_tokens(straggler, 0, 8, 188) >= 32003.5


@pytest.mark.parametrize("path", sorted((CONFIGS.parent / "step_model").glob("*/*.json")),
                         ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_exported_models_predict(path):
    from rollout_sched.perf.step_model import load

    model, eng, overhead = load(path)
    # the model's name, also for a kept copy such as <model>.pre_g1024.json
    name = Path(json.loads(path.read_text())["model"]).name
    spec = ModelSpec.from_hf_config(CONFIGS / name)
    t = [model.predict(spec, eng, Step.decode([c] * 32)) for c in (512, 8192)]
    assert 1e-3 < t[0] < t[1] < 1.0  # milliseconds to sub-second, growing with context
    assert overhead is not None and 0.9 < overhead["scale_decode"] < 1.2

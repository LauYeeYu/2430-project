import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from rollout_sched.perf.model_spec import ModelSpec
from rollout_sched.perf.step_model import (
    EngineConfig,
    Step,
    StepModel,
    load,
    stack_work,
    step_work,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs" / "models"
ENG = EngineConfig(decode_capture_bs=(1, 2, 4, 8, 16, 512), prefill_capture_tokens=(4, 8, 64, 2048),
                   tp_size=4)


@pytest.fixture
def moonlight():
    return ModelSpec.from_hf_config(CONFIGS / "Moonlight-16B-A3B")


def test_moonlight_spec(moonlight):
    s = moonlight
    assert (s.n_experts, s.experts_per_tok, s.n_shared_experts) == (64, 6, 2)
    assert (s.moe_intermediate, s.first_dense_layers, s.moe_layers) == (1408, 1, 26)
    assert (s.kv_lora_rank, s.qk_rope_dim, s.qk_nope_dim, s.v_head_dim) == (512, 64, 128, 128)
    experts = s.n_experts * s.expert_params * s.moe_layers
    total = sum(n * k * layers for n, k, layers in s.gemms) + experts
    assert 15.9e9 < total + 2 * s.vocab * s.hidden < 16.0e9  # 16B parameters
    # SGLang's log on one TP-4 rank: "KV Cache is allocated. #tokens: 860314, KV size: 24.92 GB"
    rank = s.shard(4)
    assert rank.kv_bytes_per_token == 27 * (512 + 64) * 2
    assert round(860314 * rank.kv_bytes_per_token / 2**30, 2) == 24.92
    assert (rank.n_q_heads, rank.moe_intermediate, rank.intermediate) == (4, 352, 2816)
    assert (rank.kv_lora_rank, rank.n_experts) == (512, 64)  # latent and experts not split


def test_dense_spec_unchanged():
    q = ModelSpec.from_hf_config(CONFIGS / "Qwen3-8B")
    assert not (q.moe or q.mla) and q.moe_layers == 0
    assert q.gemms == [(n, k, q.n_layers) for n, k in q.layer_gemms]
    w = step_work(q, replace(ENG, tp_size=1), Step.decode([100] * 8))
    assert w["moe_flops"] == w["moe_bytes"] == 0


def test_moe_work(moonlight):
    rank = moonlight.shard(4)
    works = [step_work(moonlight, ENG, Step.decode([600] * b)) for b in (1, 8, 64, 512)]
    for b, w in zip((1, 8, 64, 512), works, strict=True):
        assert w["moe_flops"] == 2.0 * b * 6 * rank.expert_params * 26  # real tokens only
    one = works[0]["moe_bytes"] / 2 / 26
    assert one == pytest.approx(6 * rank.expert_params + 6 * (2 * 2048 + 3 * 352))  # 6 experts
    per_token = np.array([w["moe_bytes"] for w in works]) / [1, 8, 64, 512]
    assert np.all(np.diff(per_token) < 0)  # experts' weights are shared by the batch
    every = 64 * rank.expert_params + 512 * 6 * (2 * 2048 + 3 * 352)
    assert works[-1]["moe_bytes"] / 2 / 26 == pytest.approx(every)  # all 64 experts touched


def test_mla_attention_dispatch(moonlight):
    def flops_per_pair(step):
        w = step_work(moonlight, ENG, step)
        q, c = step.extend, step.prefix
        return w["attn_flops"] / (q * c + q * (q + 1) / 2).sum() / 27 / 4, w  # per head

    absorbed, mha = 2 * (2 * 512 + 64), 2 * (128 + 64 + 128)
    f, w = flops_per_pair(Step.decode([1000] * 64))
    assert f == absorbed and w["kv_bytes"] == 64 * 1000 * 27 * 576 * 2
    assert w["sm_tokens"] > 0  # one latent KV head
    f, w = flops_per_pair(Step("extend", np.array([99.0]), np.array([1.0])))  # eager refill
    assert w["graph"] == 0 and f == absorbed
    f, w = flops_per_pair(Step("extend", np.zeros(4), np.full(4, 16.0)))  # graph prefill
    assert w["graph"] == 1 and f == absorbed
    f, w = flops_per_pair(Step("extend", np.zeros(1), np.array([4096.0])))  # eager prefill
    assert w["graph"] == 0 and f == mha
    def mixed(cached):  # eager: a 3,000-token prefill and a decode row
        step = Step("extend", np.array([0.0, cached]), np.array([3e3, 1.0]))
        return step_work(moonlight, ENG, step)

    short, long = mixed(4000.0), mixed(9000.0)
    assert short["gemm_flops"][2] == pytest.approx(long["gemm_flops"][2] * 3008 / 12032)  # absorbed
    assert long["gemm_flops"][2] == 2.0 * 12032 * 4 * 512 * 128 * 27  # w_kc expands 12,001 tokens


def test_moe_fit_and_json(moonlight):
    steps = [Step("extend", np.zeros(1), np.array([t])) for t in (64.0, 512.0, 2048.0, 8192.0)]
    steps += [Step.decode([c] * r) for c in (300, 1000, 4000) for r in (1, 8, 64, 256, 512)]
    work = stack_work([step_work(moonlight, ENG, s) for s in steps])
    truth = StepModel({**StepModel().params, "t_comm": 8e-6, "B_comm": 300e9, "F_moe": 250e12,
                       "B_moe": 2e12}, tp=True, moe=True)
    m = StepModel.fit(work, truth.predict_work(work))
    assert m.moe and m.tp and np.allclose(m.predict_work(work), truth.predict_work(work), rtol=0.02)
    d = m.to_json()
    assert d["moe"] and {"F_moe", "B_moe"} <= set(d["params"])
    assert StepModel.from_json(json.loads(json.dumps(d))).moe
    assert "moe" not in StepModel(tp=True).to_json()  # dense exports keep their format
    with pytest.raises(ValueError):  # a MoE step needs a model fitted with MoE
        StepModel(tp=True).predict_work(work)


def golden_grid() -> list[Step]:
    rng = np.random.default_rng(0)
    g = [Step.decode([128]), Step.decode([4096] * 64), Step.decode([1100] * 300),
         Step.decode(np.linspace(100, 8000, 1024).round())]
    ctx = rng.integers(600, 1600, 64)
    g.append(Step("decode", ctx - 1.0, np.ones(64), np.repeat(np.arange(8), 8), np.full(64, 500.0)))
    return g + [Step("extend", np.array([99.0]), np.array([1.0])),
                Step("extend", np.zeros(16), np.full(16, 100.0)),
                Step("extend", np.zeros(1), np.array([6000.0])),
                Step("extend", np.array([2048.0]), np.array([4096.0])),
                Step("extend", np.r_[0.0, rng.integers(1000, 3000, 63)], np.r_[512.0, np.ones(63)]),
                Step("extend", np.array([0.0, 30000.0]), np.array([512.0, 1.0])),
                Step("extend", np.full(8, 500.0), np.ones(8))]


# Predictions (s) of the Qwen3-8B exports on golden_grid() before the model learned MoE and MLA.
GOLDEN = {
    "fasrc-h100": [
        0.006927185503584238, 0.020199363807205235, 0.02819268544761073,
        0.2340462761276202, 0.01010480044534438, 0.016508254505635426,
        0.04629492990723647, 0.17425716916850964, 0.12179142288262863,
        0.02261911963233711, 0.022119154891185277, 0.007698712196930903,
    ],
    "fasrc-h100-tp2": [
        0.004677222261517906, 0.011988862876890029, 0.02432243781577691,
        0.12882807154351558, 0.006912974940195111, 0.024161657963381735,
        0.03293670980188034, 0.11849268158486866, 0.08181691992084819,
        0.01570316853538392, 0.017111534572133085, 0.005585949745045154,
    ],
    "fasrc-h100-tp4": [
        0.0034395546826583145, 0.007371678830067417, 0.011214430063449542,
        0.06991983274142313, 0.00482889616029907, 0.022640263426709398,
        0.018857765783625035, 0.06487607203645113, 0.04515063936776637,
        0.009634582060966877, 0.00943301945881525, 0.00552691937568712,
    ],
    "h200b": [
        0.005340219547393809, 0.014569981127386368, 0.022202339257711992,
        0.168259891451216, 0.007886629845670037, 0.00906112567401525,
        0.04154328142354799, 0.15678506569842518, 0.10948362508631578,
        0.019130503067475692, 0.01927167131468699, 0.00596451093535274,
    ],
    "h200b-tp2": [
        0.003859114434868582, 0.009098180062113465, 0.015489080938137063,
        0.09359645908192947, 0.00573560913675106, 0.011608587288061398,
        0.030439799522914666, 0.10904926911406217, 0.0752716015164984,
        0.013915623332168281, 0.016256799514628748, 0.004486472139634332,
    ],
    "rtx6000c": [
        0.011301527188855132, 0.03587164772684425, 0.05886417888379924,
        0.45290032866266305, 0.01684911231005594, 0.014243011638344905,
        0.11333401450940313, 0.4181906527056151, 0.2936180851855871,
        0.0533916128892565, 0.06584247290901678, 0.01287939497104244,
    ],
}


@pytest.mark.parametrize("host", sorted(GOLDEN))
def test_dense_predictions_unchanged(host):
    model, eng, _ = load(ROOT / f"configs/step_model/{host}/Qwen3-8B.json")
    spec = ModelSpec.from_hf_config(CONFIGS / "Qwen3-8B")
    got = [model.predict(spec, eng, s) for s in golden_grid()]
    np.testing.assert_allclose(got, GOLDEN[host], rtol=1e-12)


MOONLIGHT = sorted((ROOT / "configs/step_model").glob("*/Moonlight-16B-A3B.json"))


@pytest.mark.parametrize("path", MOONLIGHT, ids=lambda p: p.parent.name)
def test_moonlight_exports(path, moonlight):
    from rollout_sched.cost import step_cost

    model, eng, overhead = load(path)
    assert model.moe and model.tp and eng.tp_size == 4 and "scale_decode" in overhead
    t = [model.predict(moonlight, eng, Step.decode([600] * b)) for b in (64, 256, 512)]
    assert 2e-3 < t[0] < t[1] < t[2] < 0.05
    stock = step_cost(path.parent.name, "Moonlight-16B-A3B", max_batch=4, cache_dir=None)
    big = step_cost(path.parent.name, "Moonlight-16B-A3B", graphs=1024, max_batch=4, cache_dir=None)
    assert max(stock.eng.decode_capture_bs) == 512 and max(big.eng.decode_capture_bs) == 1024
    assert {544, 1024} <= set(big.eng.decode_capture_bs) and stock.kv_bytes == 31104
    assert 0 < stock.decode_step(4, 600) == big.decode_step(4, 600)

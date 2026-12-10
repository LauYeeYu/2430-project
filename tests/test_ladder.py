"""The labels of the Moonlight design ladder: Miles' baseline (``running``), the cap without a
ranking (``unranked``), SGLang's own admission (``gate=sglang``), the same in the one-engine and
fleet sweeps and in the real-engine replay; prompt lengths from the study; the ladder script and
its report."""

import csv
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from rollout_sched import ladder_report, lengths, shadow, study_replicas, study_settings
from rollout_sched.cost import h200_tp2_qwen3_8b
from rollout_sched.fleet import label_plan
from rollout_sched.perf import replay_run as rr
from rollout_sched.predict import History
from rollout_sched.sim import EngineConfig, Rollout

ROOT = Path(__file__).resolve().parents[1]
N_PROMPTS, N_SAMPLES, MAX_LEN = 8, 4, 1024  # per step
CAP = 6
BASE = f"default/clip=stock/graphs=all/running={CAP}"
MIRROR = f"fleet/split=dataset/cap={CAP}/rank=0/unranked=1/gate=sglang/clip=stock/keep=0"
ONE_MIRROR = f"ours/cap={CAP}/rank=0/unranked=1/gate=sglang/clip=stock/keep=0"
SAME = ("makespan", "prefills", "peak", "retractions", "cap")


def write_study(path: Path, prompt_len: bool = True) -> Path:
    """Two epochs of two steps, 8 prompts x 4 samples each, some at the 1,024-token limit."""
    rng = np.random.default_rng(1)
    rows = []
    for epoch in (1, 2):
        for half in (0, 1):
            for p in range(half * N_PROMPTS, (half + 1) * N_PROMPTS):
                for k in range(N_SAMPLES):
                    n = MAX_LEN if (p + k + epoch) % 7 == 0 else int(rng.integers(20, 600))
                    row = {"prompt_id": f"{p:04d}", "epoch": epoch,
                           "rollout_id": 2 * (epoch - 1) + half, "sample": k, "length": n,
                           "truncated": int(n == MAX_LEN), "reward": 0.0}
                    if prompt_len:
                        row["prompt_len"] = 40 + 10 * p
                    rows.append(row)
    path.mkdir(parents=True, exist_ok=True)
    with open(path / "lengths.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    return lengths.load(write_study(tmp_path_factory.mktemp("study")))


@pytest.fixture(scope="module")
def cost():
    return h200_tp2_qwen3_8b(max_batch=64, cache_dir=None)


@pytest.fixture(scope="module")
def ctx(study, cost):
    return {"fleet": study_replicas.context(study, cost, cost),
            "one": study_settings.context(study, cost, cost)}


def test_prompt_lengths_come_from_the_study(study, tmp_path):
    s = study.step_slice(2)
    assert study.prompt_lens(s, 100).tolist() == (40 + 10 * study.prompt[s]).tolist()
    assert study.max_len == MAX_LEN
    plain = lengths.load(write_study(tmp_path, prompt_len=False))
    assert plain.prompt_len is None and (plain.prompt_lens(s, 100) == 100).all()


@pytest.mark.parametrize("kv", [4000, 100_000])  # memory short (SGLang's latch) or not
@pytest.mark.parametrize("step", [0, 2])  # epoch 1 (no ranking) and epoch 2
def test_baseline_is_reproduced_by_our_design_with_every_design_off(ctx, study, cost, kv, step):
    a, b = study_replicas.simulate_step(ctx["fleet"], step, 2, [kv], [BASE, MIRROR])
    assert all(a[k] == b[k] for k in SAME) and a["cap"] == CAP and max(a["peak"]) <= CAP
    assert min(a["prefills"]) > 2  # a freed slot is refilled: one prefill per refill
    a, b = study_settings.simulate_step(ctx["one"], step, [kv], [BASE, ONE_MIRROR])
    assert all(a[k] == b[k] for k in SAME if k != "cap") and a["peak"] == CAP
    # the real-engine replay: same requests and settings on each replica, same simulation
    H = ctx["fleet"]["history"]
    for i in (0, 1):
        sims = []
        for label in (BASE, MIRROR):
            launch = rr.resolve(label, study, H, [step], 2, i)
            assert launch.cap == CAP and launch.server_args()["max_running_requests"] == CAP
            rows, _ = rr.plan(rr.parse_label(label), EngineConfig(), H, study, step, 2, i)
            rec = {"config": label, "step": step, "launch": asdict(launch), "host": "h",
                   "model": "m", "replicas": 2, "replica": i,
                   "engine": {"max_total_num_tokens": kv, "chunked_prefill_size": 8192,
                              "max_running_requests": CAP}}
            sims.append((rows.tolist(), rr.simulate(study, H, rec, {("h", "m", CAP): cost})))
        assert sims[0] == sims[1]


def test_cap_without_ranking_only_with_unranked(ctx, study):
    big = 100_000
    off, on = (f"fleet/split=dataset/cap={CAP}/unranked={u}/clip=stock" for u in (0, 1))
    first = study_replicas.simulate_step(ctx["fleet"], 0, 2, [big], [off, on])
    assert first[0]["cap"] is None and max(first[0]["peak"]) > CAP  # epoch 1: no ranking
    assert first[1]["cap"] == CAP and max(first[1]["peak"]) <= CAP
    later = study_replicas.simulate_step(ctx["fleet"], 2, 2, [big], [off, on])
    assert [r["cap"] for r in later] == [CAP, CAP]
    one = [f"ours/cap={CAP}/unranked={u}" for u in (0, 1)]
    assert [r["peak"] for r in study_settings.simulate_step(ctx["one"], 0, [big], one)] == [
        N_PROMPTS * N_SAMPLES, CAP]
    H = History(study)
    for label, cap in ((off, None), (on, CAP), (one[0], None), (one[1], CAP)):
        rows, sched = rr.plan(rr.parse_label(label), EngineConfig(), H, study, 0,
                              *((2, 0) if label.startswith("fleet") else (1, 0)))
        assert sched.cap == (len(rows) if cap is None else cap)


def test_gate_sglang_is_shadow_without_groups(ctx, study, cost):
    kv, step = 4000, 2  # memory short: SGLang latches
    st, H = study, ctx["one"]["history"]
    label = f"ours/cap={CAP}/gate=sglang/clip=stock"
    rec = study_settings.simulate_step(ctx["one"], step, [kv], [label])[0]
    s = st.step_slice(step)
    P = st.prompt_lens(s, 100)
    eng = EngineConfig(kv_tokens=kv, clip_new_tokens=study_settings.STOCK_CLIP,
                       max_new_tokens=st.max_len, max_running=CAP)
    sched = shadow.make_shadow(eng, H, st, step, float(P.mean()), cap=CAP, trust=False,
                               groups=False)
    sim = Rollout(cost, 1, np.unique(st.prompt[s], return_inverse=True)[1], P, st.length[s],
                  engine=eng)
    study_settings.seed_prompts(sim, sched, timed=True)
    res = sim.run(sched)
    assert (rec["makespan"], rec["prefills"]) == (res["makespan"], res["prefill_steps"][0])
    # Design 3 admits in batches: fewer prefills than SGLang's refills
    free, gated = study_settings.simulate_step(ctx["one"], step, [100_000],
                                               [label, label.replace("sglang", "shadow")])
    assert gated["prefills"] < free["prefills"]
    # the fleet's replicas, and the replay, drop the gate too
    fleet = f"fleet/split=dataset/cap={CAP}/gate=sglang"
    c = study_replicas.parse(fleet)
    _, cap, _, floor = label_plan(c, H, st.prompt[s], step, eng, 100)
    assert cap == CAP and floor == shadow.group_floor(eng, 100)
    rows, sched = rr.plan(rr.parse_label(fleet), eng, H, st, step, 2, 0)
    assert not sched.groups
    _, params, _, _ = rr.step_requests(st, step, sched, max_new=st.max_len, rows=rows)
    assert all("floor" not in p["custom_params"] for p in params)
    rows, sched = rr.plan(rr.parse_label(fleet.replace("sglang", "shadow")), eng, H, st, step,
                          2, 0)
    assert sched.groups


def test_labels_reject_unknown_keys():
    for parse, label in ((study_settings.parse, "ours/cap=8/unrank=1"),
                         (study_settings.parse, "ours/gate=floor"),
                         (study_replicas.parse, "default/cap=8"),
                         (study_replicas.parse, "fleet/running=8"),
                         (study_replicas.parse, "ours/cap=8")):
        with pytest.raises(ValueError):
            parse(label)
    assert study_settings.parse(BASE)["running"] == str(CAP)
    assert study_replicas.parse(MIRROR)["gate"] == "sglang"
    with pytest.raises(ValueError, match="do not apply"):
        rr.resolve("default/clip=stock/unranked=1", None, None, [0])


def test_grid_lights_follow_the_groups():
    lights = lambda labels: sorted({int(x.split("light=")[1].split("/")[0]) for x in labels
                                    if "light=" in x})
    assert lights(study_replicas.grid(2)) == [0, 1, 2, 4, 8, 16, 32]
    assert lights(study_replicas.grid(2, 256)) == [0, 1, 2, 4, 8, 16, 32, 64]


def _rec(step, epoch, config, makespan, cap, peak=(4, 4), prefills=(10, 12), retracted=2):
    return {"step": step, "epoch": epoch, "kv": 1000, "replicas": 2, "config": config,
            "makespan": makespan, "cap": cap, "peak": list(peak), "prefills": list(prefills),
            "retractions": retracted}


def test_ladder_report_replays_the_cap_per_epoch():
    base, a, b = "default/running=4", "fleet/cap=all", "fleet/cap=2"
    recs = []
    for step, epoch in ((0, 1), (1, 1), (2, 2), (3, 3)):
        recs.append(_rec(step, epoch, base, 10.0, 4))
        recs.append(_rec(step, epoch, a, 8.0, None))
        # a cap that binds only once a ranking exists, and wins in epoch 2
        recs.append(_rec(step, epoch, b, 8.0 if epoch == 1 else 6.0, None if epoch == 1 else 2))
    fams = [("ladder", "base", [base]), ("ladder", "replayed", [a, b])]
    text = ladder_report.report(recs, fams, {"model": "m", "replicas": 2})
    rows = [x for x in text.splitlines() if x.startswith(("| base", "| replayed"))]
    # epochs 1 and 2 run no cap (nothing to replay, then a tie), epoch 3 the cap of 2
    assert rows[0].startswith("| base | 1.000 | 1.000 | 1.000 | 11 | 1.0 | 4 | 4 · 4 · 4 |")
    assert rows[1].startswith(f"| replayed | {(8 * 3 + 6) / 40:.3f} | 0.800 | {14 / 20:.3f} |")
    assert rows[1].endswith("| all · all · 2 |")
    with pytest.raises(ValueError, match="no records"):
        ladder_report.report(recs, fams + [("loo", "x", ["fleet/cap=3"])], {})


def test_moonlight_ladder_script_writes_parseable_families(tmp_path):
    out = tmp_path / "ladder"
    subprocess.run(["bash", str(ROOT / "scripts/moonlight_ladder.sh")], check=True,
                   env={"PATH": "/usr/bin:/bin", "PY": "true", "OUT": str(out)},
                   capture_output=True)
    fams = ladder_report.read_families(out / "families.tsv")
    labels = (out / "labels.txt").read_text().split()
    assert fams[0][2] == ["default/clip=stock/graphs=all/running=512"]
    assert sorted({c for _, _, f in fams for c in f}) == sorted(labels)
    for c in labels:
        study_replicas.parse(c)
        rr.parse_label(c)
    replayed = [f for _, _, f in fams if len(f) > 1]
    caps = [[x.split("/cap=")[1].split("/")[0] for x in f] for f in replayed]
    assert caps and all(c == [str(x) for x in study_settings.CAPS] for c in caps)  # no cap first
    mirror = "fleet/split=dataset/cap=512/rank=0/unranked=1/gate=sglang/clip=stock/keep=0"
    assert [f for s, _, f in fams if s == "check"] == [[mirror]]

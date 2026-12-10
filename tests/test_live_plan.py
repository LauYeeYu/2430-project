"""The live rollout's history and step plan (``rollout_sched.live``): the history's rules on small
cases, and on the Moonlight trace the same ranking, reservation and requests as the simulator's
history and the offline replay (``perf.replay_run.plan`` + ``step_requests``)."""

import gzip
import shutil
from pathlib import Path

import numpy as np
import pytest

from rollout_sched import lengths
from rollout_sched.fleet import label_plan
from rollout_sched.live import protocol
from rollout_sched.live.history import LiveHistory
from rollout_sched.live.plan import check_label, plan_step
from rollout_sched.perf import replay_run as rr
from rollout_sched.predict import History
from rollout_sched.sim import EngineConfig
from rollout_sched.study_settings import STOCK_CLIP, clip_for, epoch_means

ROOT = Path(__file__).resolve().parents[1]
TRACE = ROOT / "data/length_study_moonlight_e5"
TRACE_GZ = ROOT / "traces/moonlight-16b-a3b-gsm8k/lengths.csv.gz"  # tracked copy of the same CSV
OURS = "fleet/split=dataset/cap=512/rank=1/unranked=1/gate=shadow/clip=emean/keep=1"
BASELINE = "default/clip=stock/graphs=all/running=512"


def fleet(rank, gate, clip, keep) -> str:
    """An ablation label, as in ``rollout_sched.demo.LADDER``."""
    return f"fleet/split=dataset/cap=512/rank={rank}/unranked=1/gate={gate}/clip={clip}/keep={keep}"


ABLATIONS = [fleet(*a) for a in (
    (1, "sglang", "stock", 0), (1, "shadow", "stock", 0), (1, "shadow", "emean", 0),
    (0, "shadow", "emean", 1), (1, "sglang", "emean", 1), (1, "shadow", "stock", 1),
    (0, "shadow", "stock", 0), (0, "sglang", "stock", 0))]


def test_suspicion_is_history_max_all():
    """The two-prompt case of test_sim.test_expected_max_and_ranking_scores."""
    h = LiveHistory()
    h.record(["a", "b"], [[100, 100], [10, 10]])  # epoch 1
    h.record(["a", "b"], [[10, 30], [20, 20]])  # epoch 2, mean 20
    assert h.suspicion(["a", "b", "new"]) == pytest.approx([30 / 20, 20 / 20, 0])
    # before step 1, only epoch 1 counts (relative to its mean, 55)
    assert h.suspicion(["a", "b"], step=1) == pytest.approx([100 / 55, 10 / 55])
    assert h.suspicion(["a"], step=0) == pytest.approx([0])
    with pytest.raises(ValueError, match="max_all"):
        h.suspicion(["a"], score="max")


def test_epoch_and_clip():
    h = LiveHistory()
    assert h.epoch_of(["a", "b"]) == 1 and h.clip(1) == STOCK_CLIP
    h.record(["a", "b"], [[100, 300], [200, 200]])
    h.record(["c", "d"], [[10, 10], [20, 20]])
    assert h.clip(1) == round(860 / 8)  # epoch 1: every finished step
    assert h.epoch_of(["a", "b"]) == 2 and h.clip(2) == round(860 / 8)
    h.record(["a", "b"], [[1, 1], [1, 1]])
    assert h.clip(2) == round(860 / 8)  # the previous epoch only, not this one's finished steps
    assert h.clip(3) == 1
    # a batch across two epochs (or with a repeated prompt) takes its majority's epoch
    assert h.epoch_of(["a", "c", "d"]) == 2 and h.epoch_of(["a", "b", "c"]) == 3
    assert h.epoch_of(["a", "c"]) == 2  # a tie: the earlier
    assert h.epoch_of(["c", "c", "c", "a", "b"]) == 3  # a key counts once


def test_record_merges_repeated_prompts_and_refuses_a_step_twice():
    h = LiveHistory()
    h.record(["a", "a", "b"], [[4, 4], [8, 8], [6, 6]], rollout_id=7)
    assert h.epoch_of(["a"]) == 2 and h.suspicion(["a"]) == pytest.approx([8 / 6])
    with pytest.raises(ValueError, match="already recorded"):
        h.record(["c"], [[1]], rollout_id=7)
    with pytest.raises(ValueError):
        h.record(["c"], [[1], [2]])
    with pytest.raises(ValueError):
        h.record(["c"], [[]])


def test_json_round_trip(tmp_path):
    h = LiveHistory()
    h.record(["a", "b"], [[100, 300], [200, 200]], rollout_id=0)
    h.record(["c", "a"], [[10, 10], [20, 50]], rollout_id=1)
    path = tmp_path / "history.json"
    h.save(path)
    g = LiveHistory.load(path)
    assert g.to_json() == h.to_json() and g.n_steps == 2
    keys = ["a", "b", "c", "x"]
    assert (g.suspicion(keys) == h.suspicion(keys)).all()
    assert (g.clip(2), g.epoch_of(keys)) == (h.clip(2), h.epoch_of(keys))
    with pytest.raises(ValueError, match="already recorded"):
        g.record(["d"], [[1]], rollout_id=1)
    with pytest.raises(ValueError, match="format"):
        LiveHistory.from_json({"format": 0, "steps": []})


def test_labels():
    assert check_label(BASELINE) is None
    assert check_label("default/clip=stock/graphs=stock") is None
    for label in [OURS, *ABLATIONS]:
        assert check_label(label)["split"] == "dataset"
    for label in ("default/clip=emean/graphs=all/keep=1",  # the tuned default
                  "fleet/split=deal/light=8/cap=512/unranked=1",
                  "fleet/split=dataset/cap=512",  # no cap in epoch 1: not a launch setting
                  "fleet/split=dataset/cap=all/unranked=1",
                  "fleet/split=dataset/cap=512/unranked=1/score=max",
                  "fleet/split=dataset/cap=512/unranked=1/clip=mean",
                  "fleet/split=dataset/cap=512/unranked=1/keep=2",
                  "ours/cap=512"):
        with pytest.raises(ValueError):
            check_label(label)
    h = LiveHistory()
    assert plan_step(BASELINE, h, ["a"], [2], 1, [10**6], 1024, [100], "s") is None


def test_plan_on_a_small_batch():
    h = LiveHistory()
    h.record(["a", "b", "c", "d"], [[10, 10], [10, 10], [10, 10], [10, 10]])
    h.record(["a", "b", "c", "d"], [[10, 10], [10, 90], [10, 10], [10, 50]])
    keys = ["a", "b", "b", "d", "e", "c"]  # "e" is new; "b" twice
    args = (h, keys, [2] * 6, 2, [10**6, 10**6], 1024, [100] * 6, "r2")
    p = plan_step(OURS, *args)
    assert p.engine == [0, 0, 0, 1, 1, 1]  # blocks in batch order
    assert p.epoch == 3 and p.clip == 25 and p.cap == 512 and p.requests == [6, 6]
    # by score (b 90/25, d 50/25, a and c 10/25, e none), ties in batch order
    assert p.prefill == [[1, 0], [3, 5, 4]]  # b's prompt once
    prio = {(g, k): x[protocol.PRIORITY] for g, ps in enumerate(p.params) for k, x in enumerate(ps)}
    assert [prio[1, 0], prio[1, 1], prio[2, 0], prio[0, 1]] == [6, 5, 4, 1]
    assert [prio[3, 0], prio[5, 0], prio[4, 1]] == [6, 4, 1]
    assert p.submit_order == [1, 3, 2, 5, 0, 4]
    assert p.params[0][0] == {protocol.PRIORITY: 2, protocol.FLOOR: 64, protocol.RESERVE: 25,
                              protocol.STEP: "r2", protocol.STEP_N: 6}
    s = p.summary()
    assert s["groups"] == [3, 3] and s["ranked"] == 5 and s["top"][0]["key"] == "b"
    # design parts off: no floor (gate=sglang), stock clip, no prefill (keep=0)
    q = plan_step(fleet(0, "sglang", "stock", 0), *args)
    assert q.floor is None and q.clip is None and q.prefill == [[], []]
    assert set(q.params[0][0]) == {protocol.PRIORITY, protocol.STEP, protocol.STEP_N}
    assert q.params[0][0][protocol.PRIORITY] == 6  # dataset order: a first


@pytest.fixture(scope="module")
def trace(tmp_path_factory):
    path = TRACE / "lengths.csv"
    if not path.exists():  # unzip the tracked copy
        path = tmp_path_factory.mktemp("trace") / "lengths.csv"
        with gzip.open(TRACE_GZ, "rb") as src, open(path, "wb") as dst:
            shutil.copyfileobj(src, dst)
    st = lengths.load(path)
    return st, History(st), epoch_means(st)


def walk(st):
    """Each step of the trace with its prompts in the simulator's dataset order (np.unique), as
    keys (the trace's prompt ids), and a LiveHistory of the steps before it."""
    live = LiveHistory()
    for step in st.steps:
        s = st.step_slice(step)
        uniq = np.unique(st.prompt[s])
        keys = [str(st.prompt_ids[p]) for p in uniq]
        yield int(step), uniq, keys, live
        live.record(keys, [st.length[s][st.prompt[s] == p].tolist() for p in uniq], int(step))


def test_history_matches_the_simulator_on_the_trace(trace):
    st, H, means = trace
    for step, uniq, keys, live in walk(st):
        epoch = int(st.epoch[st.step_slice(step)][0])
        assert np.allclose(live.suspicion(keys), H.suspicion(uniq, step, "max_all"), rtol=0,
                           atol=1e-12), step
        assert live.epoch_of(keys) == epoch, step
        assert live.clip(epoch) == clip_for("emean", st, step, epoch, means), step


def test_plan_matches_the_replay_on_the_trace(trace):
    """Per engine, the requests in the order sent, their priorities and floor, the cap, the
    reservation and the prefilled prompts, as ``replay_run`` sends them with ``--replicas 2``:
    Ours at every step, the ablations at the epochs' first and last steps. The second engine's
    small pool makes the floor depend on the reservation."""
    st, H, means = trace
    kvs = [656_000, 60_000]
    starts = {int(st.step[st.epoch == e].min()) for e in np.unique(st.epoch)}
    edges = starts | {s - 1 for s in starts if s} | {int(st.steps[-1])}
    for step, uniq, keys, live in walk(st):
        s = st.step_slice(step)
        epoch = int(st.epoch[s][0])
        n = np.bincount(np.unique(st.prompt[s], return_inverse=True)[1]).tolist()
        for label in [OURS, *(ABLATIONS if step in edges else ())]:
            c = rr.parse_label(label)
            clip = clip_for(c["clip"], st, step, epoch, means)
            plan = plan_step(label, live, keys, n, 2, kvs, st.max_len, [rr.PROMPT_LEN] * len(n),
                             f"r{step}")
            assert plan.clip == (clip if c["clip"] == "emean" else None)
            for e, kv in enumerate(kvs):
                eng = EngineConfig(kv_tokens=kv, clip_new_tokens=clip, max_new_tokens=st.max_len)
                rows, sched = rr.plan(c, eng, H, st, step, 2, e)
                _, params, _, _ = rr.step_requests(st, step, sched, max_new=st.max_len, rows=rows)
                want = [(int(st.prompt[s][r]), int(st.sample[s][r]), p["custom_params"]["priority"],
                         p["custom_params"].get("floor")) for r, p in zip(rows, params)]
                got = sorted(((int(uniq[g]), k, x[protocol.PRIORITY], x.get(protocol.FLOOR))
                              for g, ps in enumerate(plan.params) if plan.engine[g] == e
                              for k, x in enumerate(ps)), key=lambda t: -t[2])
                assert got == want, (label, step, e)
                assert plan.cap == sched.cap and plan.requests[e] == len(rows)
                sent = list(dict.fromkeys(int(st.prompt[s][r]) for r in rows))
                assert [int(uniq[g]) for g in plan.prefill[e]] == (
                    sent if c["keep"] == "1" else [])
            for ps in plan.params:
                for x in ps:
                    assert x.get(protocol.RESERVE) == plan.clip and x[protocol.STEP] == f"r{step}"


def test_floor_uses_the_batch_prompt_length_as_the_simulator(trace):
    """With the trace's own prompt lengths, the floor is study_replicas' (``label_plan`` with the
    step's mean prompt length per request)."""
    st, H, means = trace
    kv = 60_000
    for step, uniq, keys, live in walk(st):
        if step not in (0, 1, 29, 144):
            continue
        s = st.step_slice(step)
        P = st.prompt_lens(s, rr.PROMPT_LEN)
        plens = [int(P[st.prompt[s] == p][0]) for p in uniq]
        plan = plan_step(OURS, live, keys, [8] * len(uniq), 2, [kv, kv], st.max_len, plens, "t")
        epoch = int(st.epoch[s][0])
        eng = EngineConfig(kv_tokens=kv, max_new_tokens=st.max_len,
                           clip_new_tokens=clip_for("emean", st, step, epoch, means))
        floor = label_plan(rr.parse_label(OURS), H, st.prompt[s], step, eng, float(P.mean()))[3]
        assert plan.floor == [floor, floor]

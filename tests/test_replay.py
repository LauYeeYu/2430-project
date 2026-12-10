"""The real-engine replay (``perf.replay_run``) without a GPU: workloads, settings, priorities,
counters, and the length-forcing logit processor (with torch and SGLang, if installed)."""

import csv
from types import SimpleNamespace

import numpy as np
import pytest

from rollout_sched import lengths
from rollout_sched.perf import replay_run as rr
from rollout_sched.predict import History

N_PROMPTS, N_SAMPLES = 8, 4  # per step


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    """Two epochs of two steps, each 8 prompts x 4 samples; prompt 3 hits the 4,096 limit."""
    path = tmp_path_factory.mktemp("study") / "lengths.csv"
    rng = np.random.default_rng(0)
    rows = []
    for epoch in (1, 2):
        for half in (0, 1):
            step = 2 * (epoch - 1) + half
            for p in range(half * N_PROMPTS, (half + 1) * N_PROMPTS):
                for k in range(N_SAMPLES):
                    n = 4096 if p == 3 and k == 0 else int(rng.integers(20, 600))
                    rows.append({"prompt_id": f"{p:04d}", "epoch": epoch, "rollout_id": step,
                                 "sample": k, "length": n, "truncated": int(n == 4096),
                                 "reward": 0.0})
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return lengths.load(path)


def test_prompt_tokens_shared_by_samples():
    a, b = rr.prompt_tokens(5), rr.prompt_tokens(5)
    assert a == b and len(a) == rr.PROMPT_LEN and rr.prompt_tokens(6) != a
    assert all(0 <= t < rr.VOCAB for t in a)


def test_parse_steps():
    assert rr.parse_steps("3") == [3]
    assert rr.parse_steps("60-62,120") == [60, 61, 62, 120]


def test_priorities_follow_the_admission_order():
    order = np.array([2, 0, 3, 1])
    prio = rr.priorities(order)
    assert prio.tolist() == [3, 1, 4, 2]
    # SGLang (schedule_low_priority_values_first=False) sorts by -priority: higher first
    assert sorted(range(4), key=lambda r: -prio[r]) == order.tolist()


def test_default_requests_are_stock(study):
    ids, params, rids, targets = rr.step_requests(study, 0)
    s = study.step_slice(0)
    assert len(ids) == N_PROMPTS * N_SAMPLES and len(set(rids)) == len(rids)
    assert targets == np.minimum(study.length[s], rr.MAX_NEW).tolist()
    for p, t in zip(params, targets):
        assert p["max_new_tokens"] == rr.MAX_NEW and p["temperature"] == 1.0
        assert p["custom_params"] == {"target": t if t < rr.MAX_NEW else rr.NEVER}
    # samples of a prompt send the same tokens, so the radix cache can share them
    first = {int(pr): ids[i] for i, pr in enumerate(study.prompt[s])}
    assert all(ids[i] == first[int(pr)] for i, pr in enumerate(study.prompt[s]))


def test_ours_requests_carry_order_priority_and_floor(study):
    c = rr.parse("ours/cap=8/floor=4/clip=stock/check=0/retract=priority")
    sched = rr.scheduler_for(c, rr.EngineConfig(), History(study), study, 2)
    _, params, rids, targets = rr.step_requests(study, 2, sched)
    prio = [p["custom_params"]["priority"] for p in params]
    assert prio == sorted(prio, reverse=True) and prio[0] == len(prio)
    assert {p["custom_params"]["floor"] for p in params} == {4}
    s = study.step_slice(2)
    assert targets == np.minimum(study.length[s], rr.MAX_NEW)[sched.order].tolist()
    # prompt 3, whose sample ran to the limit last epoch, goes first with all its samples
    assert all(r.startswith("s2_p3_") for r in rids[:N_SAMPLES])


def test_resolve_maps_designs_to_server_args(study):
    H = History(study)
    d = rr.resolve("default/clip=stock/graphs=stock", study, H, [0, 1])
    assert d.server_args() == {"enable_custom_logit_processor": True} and d.env() == {}
    o = rr.resolve("ours/cap=8/floor=auto/clip=mean/check=0/retract=priority", study, H, [2, 3])
    mean1 = round(float(study.length[study.epoch == 1].mean()))
    assert o.env() == {"SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION": str(mean1)}
    assert o.server_args() == {"enable_custom_logit_processor": True,
                               "cuda_graph_max_bs_decode": 8, "enable_priority_scheduling": True,
                               "disable_priority_preemption": True, "max_running_requests": 8,
                               "retraction_policy": "priority"}
    # epoch 1 has no ranking: no cap, graphs for every request
    u = rr.resolve("ours/cap=8/floor=auto/clip=stock/check=0/retract=length", study, H, [0])
    assert u.cap is None and u.graphs == N_PROMPTS * N_SAMPLES


def test_resolve_rejects_mixed_launches(study):
    H = History(study)
    with pytest.raises(ValueError, match="clip"):  # the previous epoch's mean changes
        rr.resolve("default/clip=mean/graphs=stock", study, H, [1, 2])
    with pytest.raises(ValueError, match="cap"):  # ranked and unranked steps
        rr.resolve("ours/cap=8/floor=auto/clip=stock/check=0/retract=length", study, H, [1, 2])
    with pytest.raises(ValueError, match="do not apply"):
        rr.resolve("default/cap=8/clip=stock/graphs=stock", study, H, [0])
    with pytest.raises(ValueError, match="per request"):
        rr.resolve("ours/cap=8/clip=pmean", study, H, [2])


def test_trace_and_event_counters():
    def step(mode, n, t, graph=True, prefix=0):
        ext = [rr.PROMPT_LEN - prefix] * n if mode == "extend" else [1] * n
        pre = [prefix] * n if mode == "extend" else [600] * n
        return {"mode": mode, "prefix": pre, "extend": ext, "wall_launch": t, "gpu_start": 1e3 * t,
                "gpu_fwd_end": 1e3 * t + 4, "gpu_sample_end": 1e3 * t + 5, "graph": graph}

    recs = [step("decode", 9, 0.5), step("extend", 64, 1.0, prefix=rr.PROMPT_LEN - 1),
            step("decode", 64, 1.1), step("extend", 2, 1.2), step("decode", 66, 1.3, False),
            step("decode", 1, 9.0)]
    recs[3]["prefix"][1], recs[3]["extend"][1] = 0, 700  # a re-prefill of 600 output tokens
    out = rr.trace_stats(recs, 1.0, 2.0)
    assert out["extend_steps"] == 2 and out["decode_steps"] == 2 and out["peak_batch"] == 66
    assert out["extend_tokens"] == 64 + 100 + 700 and out["decode_graph_steps"] == 1
    assert out["prompt_extend_tokens"] == 64 + 100  # 64 prompts hit the cache, one did not
    assert out["engine_s"] == pytest.approx(0.305)
    events = [{"event": "idle", "wall": 0.9, "holds": 5}, {"event": "start", "wall": 1.0,
              "waiting": 1024}, {"event": "retract", "wall": 1.5, "n": 3, "kept": 60},
              {"event": "idle", "wall": 2.0, "holds": 12}, {"event": "idle", "wall": 2.5,
                                                              "holds": 13}]
    assert rr.event_stats(events, 1.0, 2.0) == {"retractions": 3, "retract_events": 1,
                                                "start_waiting": [1024], "holds": 7}


def test_problem_flags_steps_that_do_not_count():
    ok = {"lengths_match": True, "mismatches": 0, "start_waiting": [1024], "n_requests": 1024}
    assert rr.problem(ok) == ""
    assert "missed" in rr.problem({**ok, "lengths_match": False, "mismatches": 3})
    assert "waiting" in rr.problem({**ok, "start_waiting": [512, 512]})
    assert "waiting" in rr.problem({**ok, "start_waiting": []})


class _Cost:
    """Constant step times; counts the prefill tokens."""

    def __init__(self):
        self.extend_tokens = 0

    def extend(self, prefix, extend, mixed=False, overlap=0.0):
        self.extend_tokens += int(sum(extend))
        return 0.01

    def decode_run(self, b, context_sum, n):
        return 0.001 * n

    def decode_step(self, b, mean_context):
        return 0.001


@pytest.mark.parametrize("kind", ["default", "ours"])
def test_seeded_simulation_starts_with_every_prompt_cached(study, kind):
    s = study.step_slice(2)
    groups = np.unique(study.prompt[s], return_inverse=True)[1]
    eng = rr.EngineConfig(kv_tokens=5000, clip_new_tokens=128)  # small: retractions
    c = rr.parse("default/clip=stock/graphs=stock" if kind == "default" else
                 "ours/cap=all/floor=auto/clip=stock/check=0/retract=priority")
    sched = rr.scheduler_for(c, eng, History(study), study, 2)
    cost = _Cost()
    sim = rr.Rollout(cost, 1, groups, np.full(len(groups), rr.PROMPT_LEN), study.length[s],
                     engine=eng)
    rr.seed_prompts(sim, sched)
    res = sim.run(sched)
    assert res["retractions"][0] > 0
    # a first admission computes one token, or the prompt if it was evicted; a re-prefill
    # recomputes the output (and the prompt, if evicted)
    misses = res["prompt_recomputed"] // rr.PROMPT_LEN
    assert cost.extend_tokens == res["extend_tokens"] == (
        sim.n - misses + res["prompt_recomputed"] + res["recomputed_tokens"])
    if kind == "ours":
        assert sched.cached == set(range(N_PROMPTS))


def test_gate_holds_fresh_requests_but_not_retracted_ones(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("sglang")
    from sglang.srt.layers import sampler
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
    from sglang.srt.managers.scheduler import Scheduler

    from rollout_sched.perf import replay_patch

    for obj, name in ((Scheduler, "get_prefill_adder_class"),
                      (Scheduler, "handle_generate_request"), (Scheduler, "on_idle"),
                      (ScheduleBatch, "retract_decode"), (PrefillAdder, "add_one_req"),
                      (sampler, "apply_custom_logit_processor")):
        monkeypatch.setattr(obj, name, getattr(obj, name))  # undone after the test
    state = replay_patch.install(None)

    def admit(adder, req, *args):  # SGLang's own admission: everything fits
        adder.can_run_list.append(req)
        return AddReqResult.CONTINUE

    monkeypatch.setattr(PrefillAdder, "add_one_req", admit)
    req = [SimpleNamespace(is_retracted=i == 0, sampling_params=SimpleNamespace(
        custom_params={"floor": 3})) for i in range(4)]
    running = SimpleNamespace(reqs=[None] * 4, batch_is_full=False, is_empty=lambda: False)
    free = {"slots": 2}
    sched = SimpleNamespace(waiting_queue=list(req), get_num_allocatable_reqs=lambda n, **kw:
                            free["slots"])
    gated = Scheduler.get_prefill_adder_class(sched)

    def prefill(*reqs):
        """One prefill round: the results, and the requests admitted."""
        a = object.__new__(gated)
        a.gate, a.can_run_list, a.running_batch = None, [], running
        out = []
        for r in reqs:
            out.append(a.add_one_req(r, False, None))
            if out[-1] != AddReqResult.CONTINUE:
                break
        return out, a.can_run_list

    other, go = AddReqResult.OTHER, AddReqResult.CONTINUE
    # too few free slots for the floor: the retracted request at the head runs, fresh ones wait
    assert prefill(*req) == ([go, other], req[:1])
    assert state["holds"] == 1 and not running.batch_is_full
    sched.waiting_queue = req[1:]
    assert prefill(*req[1:]) == ([other], []) and state["holds"] == 1  # the same hold
    # slots free, but memory cuts the batch short: held, and asked again next iteration
    free["slots"] = 8
    monkeypatch.setattr(replay_patch, "fits", lambda *a: (1, True))
    assert prefill(*req[1:]) == ([other], []) and not running.batch_is_full
    # the floor fits: admitted; a later hold counts again
    monkeypatch.setattr(replay_patch, "fits", lambda *a: (3, False))
    assert prefill(*req[1:]) == ([go] * 3, req[1:]) and state["holds"] == 1
    free["slots"] = 1
    assert prefill(*req[1:]) == ([other], []) and state["holds"] == 2


def _fake_req(prompt_len, committed, eos=(7,)):
    return SimpleNamespace(eos_token_ids=set(eos), tokenizer=None,
                           sampling_params=SimpleNamespace(stop_token_ids=None),
                           origin_input_ids=[0] * prompt_len,
                           kv=SimpleNamespace(kv_committed_len=committed))


def test_force_length_masks_then_forces():
    torch = pytest.importorskip("torch")
    pytest.importorskip("sglang")
    from rollout_sched.perf.length_force import NEVER, ForceLength

    reqs = [_fake_req(100, 100), _fake_req(100, 104), _fake_req(50, 59), _fake_req(80, 60)]
    # samples token 1 (target 3), token 5 (target 5), token 10 (never), a prefill chunk
    params = [{"target": 3}, {"target": 5}, {"target": NEVER}, {"target": 2}]
    for p, r in zip(params, reqs):
        p["__req__"] = r
    logits = torch.zeros(4, 10)
    out = ForceLength()(logits, params)
    assert out is logits
    assert torch.isinf(logits[[0, 2, 3], 7]).all()  # stop token masked
    assert (logits[[0, 2, 3]][:, [0, 1, 2, 3, 4, 5, 6, 8, 9]] == 0).all()
    assert logits[1, 7] == 0 and torch.isinf(logits[1, :7]).all()  # only the stop token left
    assert torch.multinomial(torch.softmax(logits, -1), 1)[1].item() == 7


def test_force_length_inplace_patch():
    torch = pytest.importorskip("torch")
    pytest.importorskip("sglang")
    from sglang.srt.layers import sampler

    from rollout_sched.perf import length_force

    orig = sampler.apply_custom_logit_processor
    try:
        length_force.install_inplace()
        req = _fake_req(10, 12)  # samples token 3
        entry = SimpleNamespace(processor=length_force.ForceLength(), rows=[0, 1],
                                indices=torch.tensor([0, 1]))
        info = SimpleNamespace(custom_logit_processor={0: entry},
                               custom_params=[{"target": 3, "__req__": req},
                                              {"target": 9, "__req__": req}])
        logits = torch.zeros(2, 10)
        sampler.apply_custom_logit_processor(logits, info)
        assert logits[0].argmax() == 7 and torch.isinf(logits[0, 0])
        assert torch.isinf(logits[1, 7]) and logits[1, 0] == 0
    finally:
        sampler.apply_custom_logit_processor = orig


@pytest.mark.parametrize("label", ["default/clip=mean/graphs=all/keep=1",
                                   "fleet/split=dataset/cap=8/queue=0/clip=mean",
                                   "fleet/split=deal/light=2/cap=8/queue=0/clip=mean"])
def test_replicas_partition_the_step_by_group(study, label):
    """Each replica's share keeps a prompt's samples together, the shares cover the step once,
    and the light replica holds the top-ranked prompts in rank order."""
    H, c = History(study), rr.parse_label(label)
    eng = rr.EngineConfig(clip_new_tokens=128)
    s = study.step_slice(2)
    prompts = study.prompt[s]
    shares = [rr.plan(c, eng, H, study, 2, 2, i) for i in (0, 1)]
    rows = np.concatenate([r for r, _ in shares])
    assert sorted(rows.tolist()) == list(range(len(prompts)))
    a, b = (set(prompts[r].tolist()) for r, _ in shares)
    assert not a & b
    for rows_i, sched in shares:
        if c["kind"] == "default":
            assert sched is None and (np.diff(rows_i) > 0).all()  # dataset order
            continue
        assert sched.order == list(range(len(rows_i))) and sched.cap == 8
        _, params, _, targets = rr.step_requests(study, 2, sched, rows=rows_i)
        assert targets == np.minimum(study.length[s][rows_i], rr.MAX_NEW).tolist()
        assert [p["custom_params"]["priority"] for p in params] == list(range(len(rows_i), 0, -1))
    if "light=2" in label:
        rank = np.unique(prompts)[np.argsort(-H.suspicion(np.unique(prompts), 2, "max_all"),
                                             kind="stable")]
        assert list(dict.fromkeys(prompts[shares[0][0]].tolist())) == rank[:2].tolist()
        assert len(shares[0][0]) == 2 * N_SAMPLES
    launch = rr.resolve(label, study, H, [2], 2, 1)
    assert launch.graphs == (len(shares[1][0]) if c["kind"] == "default" else 8)


def test_replicas_need_a_fixed_placement(study):
    H = History(study)
    with pytest.raises(ValueError, match="fixed placements"):
        rr.resolve("fleet/split=deal/light=2/cap=8/queue=1/clip=mean", study, H, [2], 2, 0)
    with pytest.raises(ValueError, match="several replicas"):
        rr.resolve("ours/cap=8/floor=auto/clip=mean/check=0/retract=length", study, H, [2], 2, 0)

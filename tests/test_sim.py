import ast
from pathlib import Path

import numpy as np
import pytest

from rollout_sched.bound import counting_bound, fit_envelope, ilp_bound
from rollout_sched.cost import h200_tp2_qwen3_8b
from rollout_sched.predict import Estimator
from rollout_sched.sched import Assigned, Planner, StaticSplit, Suspect
from rollout_sched.sim import Rollout

SRC = Path(__file__).resolve().parents[1] / "src" / "rollout_sched"


@pytest.fixture(scope="module")
def cost():
    return h200_tp2_qwen3_8b(max_batch=128, cache_dir=None)


@pytest.fixture(scope="module")
def env(cost):
    return fit_envelope(cost)


def test_one_request(cost):
    sim = Rollout(cost, 1, np.array([0]), np.array([100]), np.array([50]))
    out = sim.run(StaticSplit())
    # one prefill of the prompt (yields token 1), then 49 decode steps at contexts 101..149
    expect = cost.extend([0], [100]) + cost.decode_run(1, 101, 49)
    assert out["makespan"] == pytest.approx(expect)
    assert sim.generated[0] == 50


def random_rollout(seed, n_groups=6, n=4):
    rng = np.random.default_rng(seed)
    group = np.repeat(np.arange(n_groups), n)
    length = np.minimum(rng.lognormal(5, 0.8, len(group)).astype(int) + 1, 1500)
    length[rng.integers(len(group))] = 1500  # a straggler
    return group, np.full(len(group), 100), length


@pytest.mark.parametrize("seed", range(3))
def test_bound_below_every_schedule(cost, env, seed):
    group, plen, length = random_rollout(seed)
    for R in (1, 2, 3):
        res = ilp_bound(env, length, group, plen, R, solver="highs", time_limit=30)
        assert counting_bound(env, length, group, plen, R) <= res.bound + 1e-9
        rng = np.random.default_rng(seed)
        plans = [StaticSplit(), Assigned(res.assignment, priority=length),
                 Assigned(rng.integers(R, size=len(group)))]
        for sched in plans:
            sim = Rollout(cost, R, group, plen, length)
            assert sim.run(sched)["makespan"] >= res.bound * (1 - 1e-9)


def test_schedulers_finish_everything(cost, env):
    group, plen, length = random_rollout(7)
    hist = [np.array([200.0, 300.0, 1500.0])] * len(group)
    pool = np.array([100.0, 200.0, 400.0, 1500.0])
    rank = np.arange(group.max() + 1)
    for sched in (Planner(env, hist, pool, cap=8, migrate=True),
                  Suspect(env, hist, pool, rank, k=1, isolate=True, cap=8, refill=2, steal=True)):
        sim = Rollout(cost, 3, group, plen, length)
        sim.run(sched)
        assert (sim.generated == length).all()


@pytest.mark.parametrize("split,light,queue", [("dataset", 0, False), ("deal", 0, True),
                                               ("deal", 2, True), ("deal", 2, False)])
def test_fleet_keeps_groups_and_finishes(cost, split, light, queue):
    from rollout_sched.fleet import Fleet
    from rollout_sched.sim import EngineConfig

    group, plen, length = random_rollout(3, n_groups=12)
    order = np.argsort(-length, kind="stable")  # any order with a group's samples together
    order = np.concatenate([np.flatnonzero(group == g) for g in dict.fromkeys(group[order])])
    eng = EngineConfig(kv_tokens=20_000, clip_new_tokens=300, max_running=8)
    sched = Fleet(group, order, 3, cap=8, floor=4, split=split, light=light, queue=queue)
    sim = Rollout(cost, 3, group, plen, length, engine=eng)
    sched.seed(sim)
    on = {}
    admit = sched.on_admit
    sched.on_admit = lambda s, rep, rids: (on.update((r, rep.idx) for r in rids),
                                           admit(s, rep, rids))
    sim.run(sched)
    assert (sim.generated == length).all()
    owner = {}
    for r, i in on.items():  # every sample of a group runs on one replica
        assert owner.setdefault(group[r], i) == i
    if light:  # the top groups run alone on replica 0 at first
        top = set(group[order][:8].tolist())
        assert {group[r] for r in sched.initial[0]} == top
    if queue and split == "deal":
        assert sched.late > 0  # the cap held groups back, and replicas took them later


def test_estimator_conditions_on_progress():
    est = Estimator([np.array([100.0, 200.0, 300.0])], np.array([1000.0]), np.array([0]), 4096,
                    w_global=0.0)
    assert est.remaining([0], [0])[0] == pytest.approx(200)
    assert est.remaining([0], [250])[0] == pytest.approx(50)  # only the 300 is left
    assert est.remaining([0], [400])[0] == pytest.approx((4096 - 400) / 2)  # outlived history
    est = Estimator([np.array([100.0])], np.array([1000.0]), np.array([0]), 4096, w_global=0.5)
    assert est.remaining([0], [150])[0] == pytest.approx(850)  # falls back to the global pool


def test_schedulers_never_read_true_lengths():
    for name in ("sched.py", "predict.py", "shadow.py"):
        tree = ast.parse((SRC / name).read_text())
        names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        assert "_length" not in names, f"{name} reads the true lengths"


def test_follow_the_leader_uses_only_past_steps():
    from rollout_sched.choose import follow_the_leader

    # expert "a" wins steps 0-4, "b" wins from step 5 on
    recs = [{"R": 1, "step": s, "epoch": 1, "policy": p,
             "makespan": (1.0 if (p == "a") == (s < 5) else 2.0)}
            for s in range(10) for p in ("a", "b")]
    picks = [r["pick"] for r in follow_the_leader(recs, ["a", "b"], window=2)]
    # step 5 cannot see itself; step 6's window (4, 5) is a tie, broken by list order;
    # from step 7 the window holds only steps that "b" won
    assert picks == ["a"] * 7 + ["b"] * 3


def test_small_kv_pool_retracts_and_still_finishes(cost):
    from rollout_sched.sim import EngineConfig

    group, plen, length = random_rollout(3, n_groups=8, n=8)
    big = Rollout(cost, 1, group, plen, length).run(StaticSplit())
    assert big["retractions"] == [0]
    # a low reservation clip admits everything at once; a pool this small must then retract
    eng = EngineConfig(kv_tokens=4_000, clip_new_tokens=64)
    sim = Rollout(cost, 1, group, plen, length, engine=eng)
    out = sim.run(StaticSplit())
    assert out["retractions"][0] > 0 and out["recomputed_tokens"] > 0
    assert (sim.generated == np.minimum(length, eng.max_new_tokens)).all()
    assert out["makespan"] > big["makespan"]


def test_retraction_follows_keep_order(cost):
    from rollout_sched.sim import EngineConfig, Scheduler

    class KeepFirst(Scheduler):  # keep requests in index order: always retract the highest index
        def keep_order(self, sim, rep):
            return sorted(rep.running)

        def on_retract(self, sim, rep, rids):
            self.retracted = getattr(self, "retracted", []) + list(rids)

    group = np.arange(6)
    plen = np.full(6, 100)
    length = np.full(6, 1000)
    sched = KeepFirst()
    sim = Rollout(cost, 1, group, plen, length,
                  engine=EngineConfig(kv_tokens=3_000, clip_new_tokens=16))
    sim.run(sched)
    assert sched.retracted and min(sched.retracted) >= 2  # requests 0 and 1 are never retracted
    assert (sim.generated == length).all()


def test_mixed_chunk_runs_prefill_with_decode(cost):
    from rollout_sched.sim import EngineConfig

    group, plen, length = random_rollout(5)
    sep = Rollout(cost, 1, group, plen, length, engine=EngineConfig(kv_tokens=60_000))
    mixed = Rollout(cost, 1, group, plen, length,
                    engine=EngineConfig(kv_tokens=60_000, mixed_chunk=True))
    a, b = sep.run(StaticSplit()), mixed.run(StaticSplit())
    assert (mixed.generated == length).all()
    # running requests advance during prefill steps, so fewer pure decode steps are needed
    assert b["decode_steps"][0] == a["decode_steps"][0]  # mixed steps count as decode steps too
    assert b["makespan"] < a["makespan"]


def test_shadow_admission_in_batches(cost):
    from rollout_sched import shadow
    from rollout_sched.sim import EngineConfig

    # admission in whole batches: every request finishes, with few prefill steps
    group, plen, length = random_rollout(4, n_groups=8, n=8)
    eng = EngineConfig(clip_new_tokens=256)
    sched = shadow.Shadow(np.arange(len(group)), cap=32, floor=8)
    sim = Rollout(cost, 1, group, plen, length, engine=eng)
    sim.trace = []
    sim.run(sched)
    assert (sim.generated == length).all()
    assert max(t[4] for t in sim.trace) <= 32
    assert sum(t[3] == "prefill" for t in sim.trace) <= len(group) // 8 + 2


def test_shadow_caps_only_ranked_steps():
    from types import SimpleNamespace

    from rollout_sched import shadow
    from rollout_sched.sim import EngineConfig

    prompts = np.repeat(np.arange(100), 8)
    study = SimpleNamespace(prompt=prompts, step_slice=lambda s: slice(0, len(prompts)))
    eng = EngineConfig(**shadow.ENGINE)
    def history(susp, holds=True):
        return SimpleNamespace(suspicion=lambda p, s, score="max": susp(len(p)),
                               ranking_holds=lambda s, k: holds)

    ranked = history(lambda n: np.arange(n, dtype=float))
    first = history(np.zeros, holds=False)
    sched = shadow.make_shadow(eng, ranked, study, 0)
    assert sched.cap == shadow.CAP and prompts[sched.order[0]] == 99  # longest first
    assert shadow.make_shadow(eng, first, study, 0).cap == len(prompts)  # no ranking: no cap
    assert shadow.make_shadow(eng, first, study, 0, cap_unranked=True,
                              trust=False).cap == shadow.CAP
    # a ranking that missed the long responses lately: no cap unless trust is off
    missed = history(lambda n: np.arange(n, dtype=float), holds=False)
    assert shadow.make_shadow(eng, missed, study, 0).cap == len(prompts)
    assert shadow.make_shadow(eng, missed, study, 0, trust=False).cap == shadow.CAP


def test_expected_max_and_ranking_scores():
    from types import SimpleNamespace

    from rollout_sched.predict import History, expected_max

    assert expected_max(np.array([5.0]), 8) == 5.0
    # 2 draws from {0, 1}: the larger is 1 unless both are 0
    assert expected_max(np.array([0.0, 1.0]), 2) == pytest.approx(0.75)
    # two prompts over three epochs (one step each), 2 samples per prompt
    length = np.array([[100, 100], [10, 10],  # epoch 1: prompt 0, prompt 1
                       [10, 30], [20, 20],  # epoch 2
                       [10, 10], [10, 10]]).ravel()  # epoch 3 (the step scheduled)
    reward = np.array([[1, 1], [1, 1], [1, 1], [0, 0], [1, 1], [1, 1]], dtype=float).ravel()
    step = np.repeat(np.arange(3), 4)
    study = SimpleNamespace(
        step=step, epoch=step + 1, prompt=np.tile(np.repeat([0, 1], 2), 3),
        sample=np.tile([0, 1], 6), length=length, reward=reward, steps=np.arange(3),
        step_slice=lambda s: slice(4 * s, 4 * s + 4))
    study.table = lambda values=None: (length if values is None else values).reshape(3, 2, 2) \
        .transpose(1, 0, 2)
    H = History(study)
    prompts = np.array([0, 1])
    mean2 = 20.0  # step 1's mean length
    assert H.suspicion(prompts, 2) == pytest.approx([30 / mean2, 20 / mean2])
    # epoch 1 is left out once a later epoch exists
    assert H.suspicion(prompts, 2, "max_all") == pytest.approx([30 / mean2, 20 / mean2])
    assert H.suspicion(prompts, 2, "emax") == pytest.approx([25 / mean2, 20 / mean2])
    # prompt 1 failed both samples in epoch 2: its score doubles
    assert H.suspicion(prompts, 2, "max+fail") == pytest.approx([30 / mean2, 40 / mean2])


def test_radix_cache_evicts_unstarted_prompts_first(cost):
    from rollout_sched.sim import EngineConfig

    # 4 groups of 4 samples, one group at a time (max_running 4). The finished tokens of group 0
    # fill the pool while group 1 runs; the unstarted prompts of groups 2 and 3 were used last
    # at the warm-up, so they are evicted before any finished tokens, and every request of
    # those groups computes its prompt again (all 4 start in one prefill: no sharing)
    group = np.repeat(np.arange(4), 4)
    plen, length = np.full(16, 100), np.full(16, 300)
    runs = {}
    for evict in (True, False):
        eng = EngineConfig(kv_tokens=2_000, clip_new_tokens=64, max_running=4, evict=evict)
        sim = Rollout(cost, 1, group, plen, length, engine=eng)
        sim.warm_up(timed=False)
        runs[evict] = sim.run(StaticSplit())
        assert (sim.generated == length).all()
    on, off = runs[True], runs[False]
    assert on["evicted_prompts"][0] >= 2
    assert on["prompt_recomputed"] == 8 * 100  # groups 2 and 3, each sample once
    assert on["extend_tokens"] == 16 - 8 + on["prompt_recomputed"]
    assert off["prompt_recomputed"] == 0 and off["extend_tokens"] == 16
    assert on["makespan"] > off["makespan"]


def test_admission_into_empty_engine_retries_at_once(cost):
    from rollout_sched.sim import EngineConfig

    # the first prefill runs out of budget; with nothing running before it, SGLang's prefill
    # batch becomes the running batch without the batch_is_full flag, and it admits again at
    # once with the running requests' discounted reservation
    group = np.arange(40)
    eng = EngineConfig(kv_tokens=6_000, clip_new_tokens=256)
    sim = Rollout(cost, 1, group, np.full(40, 100), np.full(40, 50), engine=eng)
    sim.trace = []
    sim.run(StaticSplit())
    first, second = sim.trace[:2]
    assert first[3] == second[3] == "prefill" and second[4] > first[4]


def test_fleet_deals_top_groups_over_light_replicas(cost):
    """With lights=2, the top 2k groups alternate over replicas 0 and 1, the rest go to the
    others, and every group stays on one replica."""
    from rollout_sched.fleet import Fleet
    from rollout_sched.sim import EngineConfig

    group, plen, length = random_rollout(3, n_groups=16)
    order = np.argsort(-length, kind="stable")
    order = np.concatenate([np.flatnonzero(group == g) for g in dict.fromkeys(group[order])])
    ranked = list(dict.fromkeys(group[order].tolist()))
    sched = Fleet(group, order, 4, cap=None, floor=4, split="deal", light=2, lights=2)
    assert sched.lights == 2 and sched.light == 4
    held = [list(dict.fromkeys(group[r] for r in sched.initial[i])) for i in range(4)]
    assert held[0] == [ranked[0], ranked[2]] and held[1] == [ranked[1], ranked[3]]
    assert set(held[2]) | set(held[3]) == set(ranked[4:])
    sim = Rollout(cost, 4, group, plen, length,
                  engine=EngineConfig(kv_tokens=20_000, clip_new_tokens=300))
    sched.seed(sim)
    sim.run(sched)
    assert (sim.generated == length).all()

"""Retraction to host memory (``sim.EngineConfig.swap_gbps``, ``host_kv_gib``, ``swap_first``)."""

import numpy as np
import pytest

from rollout_sched import study_settings
from rollout_sched.bound import prefill_token_floor
from rollout_sched.cost import h200_tp2_qwen3_8b, step_cost
from rollout_sched.lengths import LengthStudy
from rollout_sched.predict import History
from rollout_sched.sched import StaticSplit
from rollout_sched.sim import SWAP_KEYS, EngineConfig, Rollout, swap_breakeven_gbps

INF = float("inf")


@pytest.fixture(scope="module")
def cost():
    return h200_tp2_qwen3_8b(max_batch=128, cache_dir=None)


def small_case():
    """8 groups of 8 samples, one straggler: a 4,000-token pool retracts ~30 times."""
    rng = np.random.default_rng(3)
    group = np.repeat(np.arange(8), 8)
    length = np.minimum(rng.lognormal(5, 0.8, len(group)).astype(int) + 1, 1500)
    length[rng.integers(len(group))] = 1500
    return group, np.full(len(group), 100), length


def run(cost, swap=None, host=None, kv=4_000, clip=64, mixed=False, warm=False, first=False):
    group, plen, length = small_case()
    eng = EngineConfig(kv_tokens=kv, clip_new_tokens=clip, mixed_chunk=mixed, swap_gbps=swap,
                       host_kv_gib=host, swap_first=first)
    sim = Rollout(cost, 1, group, plen, length, engine=eng)
    sim.trace = []
    if warm:
        sim.warm_up(timed=False)
    res = sim.run(StaticSplit())
    assert (sim.generated == length).all()
    assert sim.replicas[0].host_tokens == 0 and (sim.swapped_on < 0).all()
    return sim, res


def test_kv_bytes_per_gpu(cost):
    # Qwen3-8B: 36 layers x (K, V) x 8 KV heads x 128 x 2 bytes, split over TP 2
    assert cost.kv_bytes == 36 * 2 * 8 * 128 * 2 // 2 == 73_728
    # Qwen3-32B on one GPU: 64 layers
    assert step_cost("h200b", "Qwen3-32B", max_batch=1, cache_dir=None).kv_bytes == 262_144


@pytest.mark.parametrize("mixed", [False, True])
def test_no_host_memory_is_recompute(cost, mixed):
    """host=0: every victim falls back to SGLang's recompute, exactly as with swap off."""
    off_sim, off = run(cost, mixed=mixed)
    assert off["retractions"][0] > 0
    for swap in (50.0, INF):
        sim, res = run(cost, swap, 0.0, mixed=mixed)
        assert sim.trace == off_sim.trace
        assert res["fallbacks"] == res["retractions"] and res["swapped"] == [0]
        assert {k: v for k, v in res.items() if k not in SWAP_KEYS} == off


@pytest.mark.parametrize("kv, clip", [(4_000, 64), (3_000, 16)])
def test_free_swap_resumes_without_recomputing(cost, kv, clip):
    """With free copies and no limit, every victim is swapped out and only evicted prompts are
    computed again (not necessarily faster: a resumed straggler can be retracted again)."""
    _, off = run(cost, kv=kv, clip=clip, warm=True)
    sim, res = run(cost, INF, kv=kv, clip=clip, warm=True)
    assert res["swapped"] == res["retractions"] and res["fallbacks"] == [0]
    assert res["recompute_avoided"][0] > 0 and res["recomputed_tokens"] % 100 == 0
    assert res["extend_tokens"] < off["extend_tokens"]
    # a first admission computes one token, or its prompt if evicted; a re-prefill its output
    # and evicted prompt; a resume only its evicted prompt
    misses = res["prompt_recomputed"] // 100
    assert res["extend_tokens"] == (sim.n - misses + res["prompt_recomputed"]
                                    + res["recomputed_tokens"])
    assert any(t[3] == "resume" for t in sim.trace)


def test_copies_block_the_engine(cost):
    """Copies only add time: the same run, longer by the copy time, KV bytes over bandwidth,
    out and back in."""
    free_sim, free = run(cost, INF)
    sim, res = run(cost, 50.0)
    assert [t[3:] for t in sim.trace] == [t[3:] for t in free_sim.trace]
    assert res["copied_bytes"] == [2 * res["recompute_avoided"][0] * cost.kv_bytes]
    assert res["copy_time"][0] == pytest.approx(res["copied_bytes"][0] / 50e9)
    assert res["makespan"] == pytest.approx(free["makespan"] + res["copy_time"][0], rel=1e-12)


def test_host_budget_never_exceeded(cost):
    _, free = run(cost, INF)
    budget = free["host_peak_bytes"][0] / 2 / 2**30
    group, plen, length = small_case()
    eng = EngineConfig(kv_tokens=4_000, clip_new_tokens=64, swap_gbps=50.0, host_kv_gib=budget)
    sim = Rollout(cost, 1, group, plen, length, engine=eng)
    held, swap_out = [], sim._swap_out

    def checked(rep, rids):
        dt = swap_out(rep, rids)
        held.append(int(sim.generated[sim.swapped_on == rep.idx].sum()) * cost.kv_bytes)
        assert held[-1] == rep.host_tokens * cost.kv_bytes <= budget * 2**30
        return dt

    sim._swap_out = checked
    res = sim.run(StaticSplit())
    assert (sim.generated == length).all()
    assert res["swapped"][0] > 0 and res["fallbacks"][0] > 0
    assert res["swapped"][0] + res["fallbacks"][0] == res["retractions"][0]
    assert res["host_peak_bytes"] == [max(held)]
    assert 0 < res["host_mean_bytes"][0] < res["host_peak_bytes"][0]


def test_no_swap_at_or_below_the_breakeven(cost):
    """Where copying a token's KV out and back takes at least as long as the fastest prefill of a
    token, the engine recomputes as SGLang does; just above, it swaps."""
    be = swap_breakeven_gbps(cost)
    assert be == pytest.approx(2 * cost.kv_bytes / prefill_token_floor(cost) / 1e9)
    off_sim, off = run(cost)
    for gbps in (0.5 * be, be):
        sim, res = run(cost, gbps)
        assert sim.trace == off_sim.trace
        assert {k: v for k, v in res.items() if k not in SWAP_KEYS} == off
        assert res["swapped"] == res["fallbacks"] == res["copied_bytes"] == [0]
    assert run(cost, 1.01 * be)[1]["swapped"][0] > 0
    with pytest.raises(ValueError):
        run(cost, 0.0)


def test_swap_first(cost):
    """With ``swap_first``, every admission is offered the replica's swapped-out requests ahead of
    every other waiting request; without it, they wait behind the requests already sent."""
    behind = {}
    for first in (False, True):
        group, plen, length = small_case()
        eng = EngineConfig(kv_tokens=3_000, clip_new_tokens=64, swap_gbps=INF, swap_first=first)
        sim = Rollout(cost, 1, group, plen, length, engine=eng)
        admit, seen = sim._admit, []

        def checked(rep, offered, sim=sim, admit=admit, seen=seen):
            home = sim.swapped_on[np.asarray(offered, dtype=np.int64)] == rep.idx
            seen.append(not home[:home.sum()].all())  # one behind a request not swapped out
            return admit(rep, offered)

        sim._admit = checked
        res = sim.run(StaticSplit())
        assert (sim.generated == length).all() and (sim.swapped_on < 0).all()
        assert res["swapped"][0] > 0
        behind[first] = any(seen)
    assert behind == {False: True, True: False}


def test_swap_labels(cost, monkeypatch):
    """``/swap``, ``/host`` and ``/resume`` reach the engine; without them the record is as
    before."""
    assert study_settings.parse("default/clip=stock")["swap"] == "off"
    c = study_settings.parse("ours/cap=256/swap=inf/host=64/resume=first")
    assert (c["swap"], c["host"], c["resume"]) == ("inf", "64", "first")
    rng = np.random.default_rng(0)
    n = 2 * 4 * 8  # two epochs of one step, four prompts of eight samples
    st = LengthStudy(prompt_ids=np.arange(4), step=np.repeat([0, 1], n // 2),
                     epoch=np.repeat([1, 2], n // 2), prompt=np.tile(np.repeat(np.arange(4), 8), 2),
                     sample=np.tile(np.arange(8), n // 8),
                     length=rng.integers(200, 1500, n), truncated=np.zeros(n, dtype=bool),
                     max_len=4096)
    monkeypatch.setattr(study_settings, "_ctx", {
        "study": st, "means": study_settings.epoch_means(st), "history": History(st),
        "stock": cost, "graphs": cost})
    engines = []

    class Recorded(Rollout):
        def __init__(self, *args, engine, **kw):
            engines.append(engine)
            super().__init__(*args, engine=engine, **kw)

    monkeypatch.setattr(study_settings, "Rollout", Recorded)
    base = "default/clip=64/graphs=all"
    labels = [base, base + "/swap=50/host=0", base + "/swap=50", base + "/swap=50/resume=first"]
    plain, zero, swap, first = study_settings._one((0, [3_000], labels))
    assert [(e.swap_gbps, e.host_kv_gib, e.swap_first) for e in engines] == [
        (None, None, False), (50.0, 0.0, False), (50.0, None, False), (50.0, None, True)]
    assert first["swapped"] > 0
    assert plain["retractions"] > 0 and "swapped" not in plain
    assert {k: zero[k] for k in plain if k != "config"} == {k: plain[k] for k in plain
                                                            if k != "config"}
    assert zero["fallbacks"] == zero["retractions"]
    assert swap["swapped"] > 0 and swap["recompute_avoided"] > 0
    assert set(SWAP_KEYS) <= set(swap)


def test_admitted_elsewhere_recomputes(cost):
    """A request swapped out on one replica and admitted by another (an FCFS queue shared by
    two replicas) drops its host copy and recomputes there."""
    from rollout_sched.sim import Scheduler

    group, plen, length = small_case()
    eng = EngineConfig(kv_tokens=3_000, clip_new_tokens=64, swap_gbps=50.0)
    sim = Rollout(cost, 2, group, plen, length, engine=eng)
    res = sim.run(Scheduler())
    assert (sim.generated == length).all()
    assert all(r.host_tokens == 0 for r in sim.replicas) and (sim.swapped_on < 0).all()
    assert sum(res["swapped"]) > 0
    # some swapped-out KV was copied out but never back in
    assert sum(res["copied_bytes"]) > 2 * sum(res["recompute_avoided"]) * cost.kv_bytes

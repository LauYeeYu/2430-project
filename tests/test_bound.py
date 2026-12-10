"""The memory floor of the lower bound (``bound``, a KV pool per replica) against the simulator."""

import numpy as np
import pytest

from rollout_sched.bound import counting_bound, fit_envelope, ilp_bound, kv_area, replica_bound
from rollout_sched.cost import h200_tp2_qwen3_8b
from rollout_sched.sched import Assigned, StaticSplit
from rollout_sched.sim import EngineConfig, Rollout


@pytest.fixture(scope="module")
def cost():
    return h200_tp2_qwen3_8b(max_batch=128, cache_dir=None)


@pytest.fixture(scope="module")
def env(cost):
    return fit_envelope(cost)


def rollout(seed, n_groups=8, n=4, lo=300, hi=900):
    rng = np.random.default_rng(seed)
    group = np.repeat(np.arange(n_groups), n)
    plen = np.repeat(rng.integers(50, 150, n_groups), n)  # one prompt per group
    return group, plen, rng.integers(lo, hi, len(group))


def floor(length, group, plen, pool):
    return max(length.max() - 1, np.ceil(kv_area(length, group, plen) / pool))


def test_memory_floor_counts_what_the_simulator_holds(cost):
    """With every request started in one prefill, the decode steps hold the floor's KV
    slot-steps, g slots for a request that has generated g tokens (as SGLang) and each prompt
    while its group's longest sample decodes, plus one slot per request-step: the simulator
    allocates the step's token before checking the pool."""
    group, plen, length = rollout(0, n_groups=4, n=5, lo=2, hi=400)
    sim = Rollout(cost, 1, group, plen, length)
    held, start = [], sim._start_decode

    def counted(rep):
        used, b = sim._kv_used(rep), len(rep.running)
        dt = start(rep)
        n = rep.pending[1]
        held.append(n * used + b * n * (n + 1) // 2)  # step k holds used + (k + 1) b
        return dt

    sim._start_decode = counted
    out = sim.run(StaticSplit())
    assert (sim.t_admit == 0).all() and out["retractions"] == [0]
    assert sum(held) == kv_area(length, group, plen) + (length - 1).sum()
    assert out["decode_steps"] == [length.max() - 1]


def test_pool_none_is_the_old_bound_and_a_pool_only_raises_it(env):
    group, plen, length = rollout(1)
    d = length - 1.0
    n_groups = len(np.unique(group))
    prompts = float(plen[::4].sum() - n_groups)  # each prompt once, but its last token
    old = (np.max(env.a * d.max() + env.b * d.sum()) + env.c * (d * (plen + 1) + d * (d - 1) / 2)
           .sum() + env.pi * (prompts + len(d)))
    free = replica_bound(env, length, plen, prompts)
    assert free == pytest.approx(old, rel=1e-12)
    assert replica_bound(env, length, plen, prompts, group=group, pool=10**12) == free
    bounds = [replica_bound(env, length, plen, prompts, group=group, pool=k)
              for k in (10**6, 10**5, 10**4, 2_500)]
    assert free <= bounds[0] and np.all(np.diff(bounds) >= 0) and bounds[-1] > free
    for R in (1, 2, 3):
        c = counting_bound(env, length, group, plen, R)
        assert counting_bound(env, length, group, plen, R, pool=10**12) == c
        assert counting_bound(env, length, group, plen, R, pool=2_500) > c
    for by_group in (False, True):
        kw = {"by_group": by_group, "solver": "highs", "time_limit": 30}
        b = ilp_bound(env, length, group, plen, 2, **kw).bound
        # equal up to the solver's gap tolerance (1e-4)
        assert ilp_bound(env, length, group, plen, 2, pool=10**12, **kw).bound == pytest.approx(
            b, rel=1e-4)
        assert ilp_bound(env, length, group, plen, 2, pool=2_500, **kw).bound > b


@pytest.mark.parametrize("seed", range(2))
def test_memory_floor_below_every_schedule(cost, env, seed):
    group, plen, length = rollout(seed)
    pool = 2_500  # per replica: the floor binds on one replica and on two
    for R in (1, 2):
        res = ilp_bound(env, length, group, plen, R, solver="highs", time_limit=30, pool=pool)
        plans = [StaticSplit(), Assigned(res.assignment, priority=length),
                 Assigned(res.assignment, priority=-length)]
        for clip in (64, 1024):  # a low reservation retracts often, a high one never
            for sched in plans:
                sim = Rollout(cost, R, group, plen, length,
                              engine=EngineConfig(kv_tokens=pool, clip_new_tokens=clip))
                out = sim.run(sched)
                assert out["makespan"] >= res.bound * (1 - 1e-9)
                for r in range(R):
                    on = sim.replica == r
                    if on.any():
                        assert out["decode_steps"][r] >= floor(length[on], group[on], plen[on],
                                                               pool)
        if R == 1:
            assert floor(length, group, plen, pool) > length.max() - 1  # memory binds

